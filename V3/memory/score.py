"""Score only completed, frozen V3/memory replays on the host CPU.

Run in generation order using the original scoring environment.
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 -B -m V3.memory.score long track focus [--check]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np

from V3 import evaluate as e
from V3.evaluate import pixels, read, require, sha
from V3.revision import score as old
from V3.turn import score as turn
from .paths import RUN, BASE, ARMS

PREVIOUS = {
    "sensor": (BASE, "9c34ead397f2d9e7ba3ef85d48a26f2f87231e26de0a65adeedcc4988253f8e8"),
    "aligned": (old.RUN, turn.PREVIOUS["aligned"]),
}
PORTABLE = "032a1244cfc4c6887e5ee2ea4a28bbc73ccf0606f299ea388af695e11c9139cb"


def snapshot(root):
    result = turn.snapshot(root)
    for key, files in result.items():
        files["source_ids.npy"] = sha(root / key / "source_ids.npy")
    return result


def controls(arm, prev, keys):
    records, sealed = {}, {}
    for name in (*PREVIOUS, *ARMS[:ARMS.index(arm)]):
        parent, expected = PREVIOUS.get(name, (RUN, None))
        folder = parent / name
        path = folder / "metrics.json"
        value = sha(path)
        require(expected is None or expected == value, f"changed {name} baseline")
        score = read(path)
        require(score["arm"] == name and score["driver_matches_V3"] == 47 and
                score["lpips"] == prev["lpips"] and score["environment"] == prev["environment"],
                f"changed {name} scoring scope")
        table = {w["key"]: w for w in score["windows"]}
        require(len(table) == len(score["windows"]) == 47 and keys == table.keys(), f"{name} keys")
        records[name] = (folder, table, score["files_sha256"])
        sealed[str(path.relative_to(e.ROOT))] = value
    return records, sealed


def verify_history(path, data, anchor):
    require(sha(path) == data["sha256"], f"history hash {path}")
    with np.load(path, allow_pickle=False) as pack:
        ids, times, speeds = (pack[k] for k in ("ids", "times", "speed_time_s"))
        cutoff = float(pack["cutoff_s"])
        require(anchor == int(pack["anchor"]) and len(ids) <= 6 and
                np.array_equal(ids, anchor + np.arange(-10*len(ids), 0, 10)), f"history frame IDs {path}")
        require(np.array_equal(data["ids"], ids) and np.array_equal(data["times"], times) and
                np.array_equal(data["speed_times"], speeds) and
                np.all(abs(times - cutoff - (ids-anchor)*.05) < .035) and
                np.all((speeds <= times) & (speeds >= times-.1)) and np.all(times < cutoff),
                f"late or misaligned history {path}")
        require(data["span_s"] == (cutoff - times[0] if len(times) else 0), f"span {path}")


def check_sources(root, arm, row):
    key = row["key"]
    path, sensor = root / key, BASE / "sensor" / key
    meta = read(path / "result.json")
    lookup = meta["trace"]["shared"]["retrieval"]
    bank = lookup["bank"]
    track = lookup["tracking"]
    verify_history(RUN / "history" / (key+".npz"), bank, row["cutoff"])
    n = len(bank["ids"])
    index = np.load(path / "source_ids.npy", allow_pickle=False)
    require(index.shape == turn.MASK_SHAPE and index.dtype == np.int8 and
            np.all((index >= -1) & (index < n)), f"{key} bank index")
    require(bank["hits"] == [int((index == j).sum()) for j in range(n)], f"{key} hits")
    parts, before = turn.masks(path, arm), turn.masks(sensor, "sensor")
    added = index >= 0
    require(bank["queries"] == int(before["void"].sum()) and not np.any(added & ~before["void"]) and
            np.array_equal(before["current"], parts["current"]) and
            np.array_equal(before["outside"], parts["outside"]) and
            np.array_equal(before["retrieved"] | added, parts["retrieved"]),
            f"{key} retrieval changed known support")
    if arm == "long":
        fixed = ~before["void"]
        require(np.array_equal(pixels(path/"draft.npy")[1:][fixed], pixels(sensor/"draft.npy")[1:][fixed]),
                f"{key} modified supported samples")
    else:
        before_long = RUN / "long" / key
        require(sha(path/"source_ids.npy") == sha(before_long/"source_ids.npy") and
                bank == read(before_long/"result.json")["trace"]["shared"]["retrieval"]["bank"],
                f"{key} changed long source")
    if arm == "focus":
        earlier = read(RUN / "track" / key / "result.json")
        require(meta["draft_sha256"] == earlier["draft_sha256"] and
                meta["trace"]["source_sha256"] == earlier["trace"]["source_sha256"] and
                meta["masks_sha256"] == earlier["masks_sha256"], f"{key} changed input at fine-tuning")
    seconds = meta["seconds"]
    require(track["seconds"] == seconds["detector_cpu"] and
            seconds["total"] == seconds["observed_pipeline"] + seconds["detector_cpu"] and
            (arm != "long" or seconds["detector_cpu"] == 0), f"{key} inconsistent timing")
    if "det_sha" in track:
        det_path = RUN / "vehicles" / f"cutoff-{key}.json"
        det = read(det_path)
        require(sha(det_path) == track["det_sha"] and det["cutoff_only"] and
                det["frame"] == row["cutoff"] and det["digest"] == meta["wide_sha256"] and
                det["seconds"] == track["seconds"] and len(det["boxes"]) == track["boxes"],
                f"{key} cutoff detection mismatch")
    else:
        require(not track["proposals"] and track["seconds"] == 0, f"{key} unverified detection")
    row["tracking_input"] = track
    row["bank"] = dict(bank, frame_hits=added.sum((1,2)).tolist(),
                       by_lag={f"{(row['cutoff']-i)/20:.1f}": count
                               for i, count in zip(bank["ids"], bank["hits"], strict=True)})


def summary(rows, arm, refs):
    out = turn.summarize(rows, arm, refs)
    bank = [r["bank"] for r in rows]
    out["bank"] = dict(queries=sum(b["queries"] for b in bank),
                       hits=sum(sum(b["hits"]) for b in bank),
                       queried_windows=sum(b["queries"] > 0 for b in bank),
                       hit_windows=sum(sum(b["hits"]) > 0 for b in bank),
                       full_history_windows=sum(len(b["ids"]) == 6 for b in bank),
                       by_lag={f"{d/2:.1f}": sum(b["by_lag"].get(f"{d/2:.1f}",0) for b in bank)
                               for d in range(1,7)})
    return out


def evaluate(arm):
    require(arm in ARMS, "arm")
    root = RUN / arm
    manifest_path = RUN / (arm + "-complete.json")
    manifest = read(manifest_path)
    files = snapshot(root)
    require(manifest["arm"] == arm and len(files) == len(manifest["keys"]) == 47 and
            set(manifest["keys"]) == files.keys(), "incomplete run")
    for name, value in manifest["code"].items():
        require(sha(Path(__file__).parent / name) == value, f"changed prediction code {name}")
    if arm == "focus":
        checkpoint = RUN / "fit/adapter.pt"
        fit = read(RUN / "fit/summary.json")
        require(sha(checkpoint) == fit["sha256"], "changed fit")
        expected = dict(sha256=fit["sha256"], step=fit["steps"])
    else:
        checkpoint = BASE / "fit/portable.pt"
        require(sha(checkpoint) == PORTABLE, "changed portable adapter")
        expected = dict(sha256=PORTABLE, step=64)
    require(manifest["tuning"] == expected, "adapter checkpoint")
    for key in files:
        meta = read(root / key / "result.json")
        require(meta["code"] == manifest["code"] and meta["tuning"] == expected, f"{key} mixture")
    prev = old.archive(files)
    records, sealed = controls(arm, prev, files.keys())
    replay, track = old.metrics()
    lp, identity = old.perceptual()
    require(lp is not None and identity == prev["lpips"], "LPIPS weights")
    env = dict(device="CPU", python=platform.python_version(), numpy=np.__version__,
               torch=replay.torch.__version__, opencv=track.cv2.__version__)
    require(env == prev["environment"], "scoring environment")
    jobs = {j["key"]: j for j in read(e.I / "gpu.json")}
    rows = []
    for w in prev["windows"]:
        # old.window calls e.check_driver and then requires exact trajectories, selected index,
        # scores, heading, camera, joint and weight hashes before any scoring label is opened.
        key = w["key"]
        row = old.window(root/key, arm, w, prev["protocol"]["K"], jobs[key])
        turn.extend_window(root, arm, row, records)
        check_sources(root, arm, row)
        rows.append(row)
        print(arm, f"{len(rows)}/47", key, "LPIPS", round(row["images"][arm]["mean"]["lpips"], 5),
              "new hits", sum(row["bank"]["hits"]), "/", row["bank"]["queries"], flush=True)
    require(len(rows) == 47 and files == snapshot(root), "changed predictions")
    require(all(sha(e.ROOT/k) == v for k,v in sealed.items()), "changed controls")
    out = summary(rows, arm, records)
    groups = {g: summary([w for w in rows if w["key"] in prev["groups"][g]["keys"]], arm, records)
              for g in ("original", "curves")}
    sources = (*old.SEALED, *(Path(m.__file__).resolve() for m in (e,old,turn)),
               Path(__file__).resolve(), manifest_path, checkpoint)
    out.update(arm=arm, inference=manifest, arms=(arm, *old.CONTROLS, *records), groups=groups,
               gates=old.gates(groups["curves"], arm), windows=rows, driver_matches_V3=len(rows),
               environment=env, lpips=identity, files_sha256=files,
               source_sha256={**prev["source_sha256"], **sealed,
                              **{str(p.relative_to(e.ROOT)):sha(p) for p in sources}})
    protocol = read(BASE/"sensor/metrics.json")["protocol"]
    out["protocol"] = dict(protocol,
        latency="每窗总耗时含实测主机检测和推理链。两项分开执行后相加。单位为秒。原片预抽帧、预热、写盘、评分和浏览器发布不计入。",
        bank="在上轮扩幅仍无来源的点中检索。by_lag 为观测距离截止的标称秒数。按像素累计。区域标记取车辆运动补偿之前的支持情况。",
        primary="以 comparisons.sensor 为主。弯道验收还需单独核验车辆，不由本脚本判断。")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=ARMS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for arm in args.arms:
        out = evaluate(arm)
        dest = RUN / arm / "metrics.json"
        data = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.check or dest.exists():
            require(dest.read_text(encoding="utf-8") == data, f"{arm} metrics changed")
        else:
            tmp = dest.with_suffix(".json.tmp")
            tmp.write_text(data, encoding="utf-8")
            tmp.replace(dest)
        curves = out["groups"]["curves"]
        print(dest, curves["bank"], curves["comparisons"]["sensor"]["checks"], out["latency_s"][arm])


if __name__ == "__main__":
    main()
