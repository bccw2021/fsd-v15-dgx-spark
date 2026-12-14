"""Build or verify a portable, offline comparison of completed V3 front-view replays."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from .evaluate import FROZEN, I, JOINT, SHORT, check_driver, checked_rgb, pixels, read, require, sha, snapshot

# The legend in viewer.tpl uses these same colour stops. One fixed scale for every frame.
STOPS = np.array([[13, 23, 40], [56, 49, 124], [152, 54, 135], [237, 91, 78], [255, 221, 114]])
PALETTE = np.rint([np.interp(np.arange(193), np.arange(5) * 48, channel)
                   for channel in STOPS.T]).T.astype(np.uint8)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def png(path, image, check):
    """Reuse existing files only if they decode to the original RGB bytes."""
    require(not path.is_symlink(), f"linked image {path}")
    if not check and not path.exists():
        with path.open("xb") as stream:
            Image.fromarray(image).save(stream, "PNG", compress_level=1)
    with Image.open(path) as decoded:
        require(decoded.format == "PNG" and decoded.mode == "RGB"
                and np.array_equal(decoded, image), f"image mismatch {path}")


def export(folder, dst, w, job, *, check):
    key = folder.name
    old = I / "cases" / key
    require(sha(old / "driver.json") == job["driver_sha256"]
            and sha(old / "result.json") == job["result_sha256"], f"{key} V2 I manifest")
    prior, driver = read(old / "driver.json"), read(folder / "driver.json")
    meta = read(folder / "result.json")
    require(driver["key"] == key and driver["cutoff_frame"] == w["cutoff"]
            and w["source"] == job["source"], f"{key} source or cutoff")
    check_driver(driver, prior)
    seconds = meta["seconds"]["total"]
    require(np.isfinite(seconds) and seconds > 0, f"{key} invalid time")

    truth = pixels(JOINT / "truth" / f"{key}.npy")
    anchor, v3 = checked_rgb(folder, meta)
    v2 = pixels(old / "rgb.npy")
    require(digest(truth) == w["truth_sha256"] and np.array_equal(anchor, truth[0]), f"{key} cutoff RGB")
    require(digest(v2) == job["rgb_sha"], f"{key} V2 I RGB")
    indices = w["raw_frame_indices"]
    dt = np.asarray(w["timestamps_s"]) - driver["history_timestamp_s"][-1]
    require(indices == [w["cutoff"] + 2 * i for i in range(9)]
            and dt.shape == SHORT.shape and np.all(np.abs(dt - SHORT) <= .025), f"{key} alignment")

    # Test fixtures use an explicitly marked unmodified camera-I replay in a temporary directory.
    fixture = meta.get("viewer_test_copy") is True
    require(fixture == np.array_equal(v3[1:], v2[1:]), f"{key} unmarked or invalid V2 I test copy")
    require(not dst.is_symlink(), f"linked output {dst}")
    if not check:
        dst.mkdir(exist_ok=True)
    frames = []
    for i in range(1, 9):
        # Skip both models' reconstructions at t=0. Repeat the actual observation.
        images = {"real": truth[i], "V3": v3[i], "I": v2[i], "repeat": anchor}
        errors = {name: np.abs(image.astype(np.int16) - truth[i])
                  for name, image in images.items() if name != "real"}
        # |R| + |G| + |B| indexed at 1/3 of a colour level. Values >=64 saturate.
        images["heat"] = PALETTE[errors["V3"].sum(axis=-1).clip(max=192)]
        for name, image in images.items():
            png(dst / f"{name}-{i}.png", image, check)
        frames.append(dict(id=indices[i], ms=round(dt[i] * 1000, 3),
                           mae={name: float(x.mean()) for name, x in errors.items()},
                           yaw={"V3": driver["camera"]["yaw_right_deg"][i],
                                "I": prior["camera"]["yaw_right_deg"][i],
                                "real": w["recorded"]["yaw_right_deg"][i-1]}))
    return dict(key=key, route=w["route"], cutoff=w["cutoff"], speed=w["speed_mps"],
                seconds=None if fixture else seconds, fixture=fixture, frames=frames)


def build(replay: Path, *, check=False):
    files = snapshot(replay)
    for path in (JOINT / "score.json", I / "gpu.json"):
        require(sha(path) == FROZEN[path], f"changed archive {path}")
    prior = read(JOINT / "score.json")
    labels = {w["key"]: w for group in ("curves", "original") for w in prior[group]["windows"]}
    jobs = {w["key"]: w for w in read(I / "gpu.json")}
    require(files.keys() <= labels.keys() == jobs.keys(), "unknown replay keys")
    root = replay / "viewer-images"
    html = replay / "viewer.html"
    require(not root.is_symlink() and not html.is_symlink(), "linked report destination")
    if not check:
        root.mkdir(exist_ok=True)

    def process(key):
        return export(replay / key, root / key, labels[key], jobs[key], check=check)

    with ThreadPoolExecutor(max_workers=2) as pool:
        cases = list(pool.map(process, files))
    require(len({c["fixture"] for c in cases}) == 1, "mixed test and real results")
    require(files == snapshot(replay), "replay changed during export")
    data = json.dumps(cases, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".tpl").read_text(encoding="utf-8")
    payload = template.replace("@@DATA", data)
    if check:
        require(html.read_text(encoding="utf-8") == payload, "stale viewer.html")
    else:
        with tempfile.TemporaryDirectory(dir=html.parent) as tmp:
            page = Path(tmp) / html.name
            page.write_text(payload, encoding="utf-8")
            page.replace(html)
    print(f"{html} · {len(cases)} windows · {len({c['route'] for c in cases})} routes · "
          f"{len(cases)*40} verified RGB PNGs" + (" · V2 test copies only" if cases[0]["fixture"] else ""))
    return html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--check", action="store_true", help="Recompute and verify the HTML and PNGs read-only")
    args = parser.parse_args()
    build(args.replay, check=args.check)
