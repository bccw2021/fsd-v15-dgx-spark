"""Host CPU only. Validate splits and CAN inputs without opening replay targets."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
import mmap
from pathlib import Path
import re

import numpy as np
import torch

from .common import ROOT, RUN, read, save, sha

OLD = ROOT / "V1/training/driver"
PAIRS = ROOT / "V2/training/driver/pairs.json"
HEAD = ROOT / "runs/v2-heading-20261213"
JOINT = ROOT / "runs/v2-joint-20261213/driver"
WIDE = ROOT / "runs/v2-camera-wide-20261213/wide"
BASE = ROOT / "runs/v2-camera-landmarks-20261213/shots"
ORIGINAL = ROOT / "runs/v2-pan-contrast-20261209/dataset"
FIT = RUN / "causal"
OUT = RUN / "data_audit.json"


def prior_windows():
    """Index original video folder + native frame, never clip aliases."""
    windows = defaultdict(lambda: defaultdict(set))
    manifest = OLD / "data-manifest.json"
    assert sha(manifest) == read(OLD / "checkpoint-inspection.json")["data_manifest_sha256"]
    # Scan the pinned 347 MB compact JSON without materialising the pose labels.
    val_tokens = []
    with manifest.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        for m in re.finditer(rb'"split":"(train|val)","token":"([^"]+)"', buf):
            token = m[2].decode()
            folder, frame = token.rsplit(":", 1)
            windows["road_" + m[1].decode()][folder].add(int(frame))
            if m[1] == b"val":
                val_tokens.append(token)
    selection = read(OLD / "validation-selection.json")
    assert [val_tokens[i] for i in selection["indices"]] == selection["tokens"]
    for token in selection["tokens"]:
        folder, frame = token.rsplit(":", 1)
        windows["road_selection"][folder].add(int(frame))
    for split, rows in read(PAIRS).items():
        for r in rows:
            windows["calibration_" + split][r["source_folder"]].add(r["frame"])

    segments = read(HEAD / "segments.json")
    files = read(JOINT / "config.json")["provenance"]
    for p in (HEAD / "segments.json", JOINT / "fit_dev.npz", HEAD / "observed_can.json"):
        assert sha(p) == files[str(p.relative_to(ROOT))]
    with np.load(JOINT / "fit_dev.npz") as z:
        for sid, ix, dev in zip(z["segment"], z["ix"], z["dev"], strict=True):
            segment = segments[sid]
            assert segment["role"] == ("dev" if dev else "train")
            windows["joint_" + segment["role"]][segment["folder"]].add(int(ix))
    counts = {k: sum(map(len, index.values())) for k, index in windows.items()}
    assert counts == dict(road_train=175742, road_val=34053, road_selection=4096,
                          calibration_train=1024, calibration_dev=32, joint_train=133517, joint_dev=22385)
    return windows, counts


def overlap(rows, index):
    routes = {folder.split("/")[1] for folder in index}
    days = {route.split("|")[1][:10] for route in routes}
    exact = [r["key"] for r in rows if r["anchor"] in index.get(r["folder"], ())]
    return dict(same_day=sum(r["day"] in days for r in rows),
                same_route=sum(r["route"] in routes for r in rows),
                same_video=sum(r["folder"] in index for r in rows),
                same_cutoff=len(exact), exact_keys=exact)


def check_observations(rows, sources):
    # Reconstruct last-at-or-before measurements with a direct timestamp
    # comparison, independent of can.last's binary search.
    snapshot = read(ORIGINAL / "check.json")["snapshot"]
    raw = Path.home() / ".cache/huggingface/hub/datasets--commaai--comma2k19/snapshots" / snapshot / "raw_data"
    cans = read(RUN / "can.json")
    clips = {r["key"]: r for r in read(BASE / "index.json")}
    assert set(cans) == set(clips) == {r["key"] for r in rows if r["split"] in ("train", "dev")}
    records = read(HEAD / "observed_can.json")
    sensor_hashes = {seg["folder"]: seg["hashes"] for seg in read(HEAD / "segments.json")}
    ages = defaultdict(list)
    for r in rows:
        key, folder, anchor = r["key"], r["folder"], r["anchor"]
        assert folder.split("/")[1] == r["route"] and r["day"] == r["route"].split("|")[1][:10]
        assert sources[folder]["video.hevc"] == r["video_sha256"]
        wide = WIDE / (key + ".npz")
        assert sha(wide) == r["sha256"]
        is_fit = key in clips
        if is_fit:
            spec, directory = clips[key], BASE
            assert spec["split"] == r["split"] and spec["sha256"] == r["packet_sha256"]
        else:
            directory = HEAD / "dataset" if key.startswith("curve-") else ORIGINAL
            spec = next(a for a in read(directory / "index.json") if a["key"] == key)
        assert all(spec[k] == r[k] for k in ("route", "day", "folder", "video_sha256", "anchor"))
        path = directory / (key + ".npz")
        assert sha(path) == spec["sha256"]
        with np.load(path) as p, np.load(wide) as w:
            ids, times = (p["ids"], p["times"]) if is_fit else (p["history_ids"], p["history_time_s"])
            assert np.array_equal(w["rgb"][:, :, 192:640], p["history"][-4:])
            assert np.array_equal(w["K"], p["K"]) and np.array_equal(w["ids"], ids[-4:])
            assert np.array_equal(w["times"], times[-4:]) and np.array_equal(w["times"], r["times"])
            expected = anchor + np.arange(-6, 1, 2)
            if is_fit:
                assert np.array_equal(p["target_ids"], anchor + np.arange(0, 17, 2))
                assert p["target_times"][0] == times[-1] and np.all(np.diff(p["target_times"]) > 0)
                can = cans[key]
                assert can["folder"] == folder and can["snapshot"] == snapshot and can["cutoff"] == times[-1]
                measurements = [("speed", [can["speed_mps"]], [can["time"]])]
            else:
                expected = (expected[None, :] + np.arange(-30, 1, 10)[:, None]).ravel()
                rec = records[key]
                assert rec["clip_sha256"] == spec["sha256"] and rec["ids"] == ids.tolist()
                assert rec["t"] == times.tolist() and rec["speed_mps"] == p["history_speed_mps"].tolist()
                measurements = [("speed", rec["speed_mps"], p["history_speed_time_s"]),
                                ("steering_angle", rec["steer_deg"], rec["steer_time"])]
        assert np.array_equal(ids, expected) and ids.min() >= 0
        assert np.all(np.abs(np.diff(times) - .05 * np.diff(ids)) <= .035)
        clock = raw / folder / "global_pose/frame_times"
        assert sha(clock) == r["timestamps_sha256"] == sources[folder]["global_pose/frame_times"]
        assert np.array_equal(np.load(clock).ravel()[ids], times)
        for field, values, stamps in measurements:
            stem = raw / folder / "processed_log/CAN" / field
            for name in ("t", "value"):
                label = f"processed_log/CAN/{field}/{name}"
                assert sha(stem / name) == sensor_hashes[folder][label]
                if is_fit:
                    assert can["hashes"][label] == sensor_hashes[folder][label]
            t, v = (np.load(stem / name).ravel() for name in ("t", "value"))
            assert np.all(np.diff(t) >= 0)
            for exposure, value, stamp in zip(times[-len(values):], values, stamps, strict=True):
                i = np.flatnonzero(t <= exposure)[-1]
                assert t[i] == stamp and v[i] == value and 0 <= exposure - stamp <= .1
                if is_fit:
                    assert i == can["index"]
                ages[r["split"] + "_" + field].append(float(exposure - stamp))
    return {k: dict(samples=len(a), max_age_ms=1000 * max(a)) for k, a in ages.items()}


def audit():
    rows = [r for r in read(WIDE / "index.json") if r["split"] in ("train", "dev", "replay")]
    assert len(rows) == len({r["key"] for r in rows}) == len({(r["video_sha256"], r["anchor"]) for r in rows}) == 127
    sources = {r["source"]["folder"]: r["source"]["member_sha256"] for r in read(OLD / "external-cache-index.json")}
    assert len({s["video.hevc"] for s in sources.values()}) == len(sources)
    windows, counts = prior_windows()
    groups = {k: [r for r in rows if r["split"] == k] for k in ("train", "dev", "replay")}
    split = read(FIT / "splits.json")
    for name, group in groups.items():
        for key in ("route", "day", "video_sha256"):
            assert sorted({r[key] for r in group}) == split[name][key]
    for a, b in combinations(split, 2):
        for key in ("route", "day", "video_sha256"):
            assert set(split[a][key]).isdisjoint(split[b][key])
    assert [len(g) for g in groups.values()] == [64, 16, 47]
    state = torch.load(FIT / "adapter.pt", map_location="cpu", weights_only=True)
    assert state["config"] == read(FIT / "config.json")
    assert state["config"]["contract"] == "V3-UVE-Wan21-417x16-causal"
    assert state["train"] == sorted(r["key"] for r in groups["train"])
    for p in (BASE / "index.json", WIDE / "index.json", RUN / "can.json", ROOT / "V3/train.py"):
        assert sha(p) == state["config"]["files"][str(p.relative_to(ROOT))]
    summary = read(FIT / "summary.json")
    assert sha(FIT / "adapter.pt") == summary["weight_sha256"]
    by_key = {r["key"]: r for r in summary["rows"]}
    cans = read(RUN / "can.json")
    assert len(by_key) == len(summary["rows"]) == 80
    for r in groups["train"] + groups["dev"]:
        item = by_key[r["key"]]
        assert item["speed_mps"] == cans[r["key"]]["speed_mps"]
        assert item["wide"] == r["sha256"] and item["packet"] == r["packet_sha256"]
        assert item["split"] == r["split"] and item["cells"] > 0
    stats = check_observations(rows, sources)
    groups["original"] = [r for r in groups["replay"] if not r["key"].startswith("curve-")]
    groups["curves"] = [r for r in groups["replay"] if r["key"].startswith("curve-")]
    result = {}
    for name, group in groups.items():
        result[name] = dict(windows=len(group), routes=len({r["route"] for r in group}),
                            dates=len({r["day"] for r in group}), videos=len({r["video_sha256"] for r in group}),
                            prior={k: overlap(group, index) for k, index in windows.items()})
    nearest = {r["key"]: min((x - r["anchor"] for x in windows["road_selection"][r["folder"]]),
                              key=lambda d: (abs(d), d)) for r in groups["curves"]}
    inputs = [Path(__file__), ROOT / "V3/drive.py", OLD / "data-manifest.json", OLD / "validation-selection.json",
              OLD / "external-cache-index.json", PAIRS, HEAD / "segments.json", HEAD / "observed_can.json",
              JOINT / "fit_dev.npz", FIT / "config.json", FIT / "splits.json", FIT / "summary.json", RUN / "can.json"]
    return dict(command="python3 -B -m V3.data_audit --check", groups=result, can=stats,
                disjoint=["route", "day", "video_sha256"], prior_windows=counts,
                curve_nearest_road_selection_delta_frames=nearest,
                causal_adapter_sha256=summary["weight_sha256"],
                sources_sha256={str(p.resolve().relative_to(ROOT)): sha(p) for p in inputs})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    result = audit()
    if args.check:
        assert result == read(OUT), "Audit no longer matches"
    else:
        save(OUT, result)
    print(json.dumps(result["can"], indent=2))
