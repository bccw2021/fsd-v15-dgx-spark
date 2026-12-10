"""Score the declared post-hoc ablation against cache with identical camera positions."""
import argparse
import json
import statistics
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from .audit import digest, overlap, read
from .inputs import RUN, sha
from .make_video import encode, probe
from .quality import measure
from .report import CASES, gate


def one_case(key, check):
    root = RUN / "scope" / key
    base, trial = RUN / key / "cache", root / "scope"
    manifest = read(root.parent / "complete.json")
    assert sha(trial / "result.json") == manifest["sha"][key]
    a, b = (read(p / "result.json") for p in (base, trial))
    for k in ("input_sha", "pose_sha", "noise_sha", "start_sha", "feature_sha"):
        assert a[k] == b[k], (key, k)
    poses, K = (np.load(base / s) for s in ("poses.npy", "K.npy"))
    assert np.array_equal(poses, np.load(trial / "poses.npy"))
    assert np.array_equal(K, np.load(trial / "K.npy"))
    rgb0, rgb1 = (np.load(p / "rgb.npy", mmap_mode="r") for p in (base, trial))
    assert digest(rgb0) == a["rgb_sha"] and digest(rgb1) == b["rgb_sha"]
    ref, masks = measure(rgb0, poses, K, store=True)
    cand, _ = measure(rgb1, poses, K, masks)
    result = dict(cache=ref, scope=cand, acceptance=gate(cand, ref),
                  sources=[sha(p / "result.json") for p in (base, trial)])
    if "pan_" in key:
        with np.load(RUN / "inputs" / (key.split("-")[0]+".npz")) as data:
            src = data["rgb"][-1]
        for label, rgb in (("cache", rgb0), ("scope", rgb1)):
            metric = overlap(rgb, src, K, poses)
            errors = [row["error"] for row in metric["rows"]]
            metric.update(first8=statistics.mean(errors[:8]), last8=statistics.mean(errors[-8:]))
            result[label]["static_overlap"] = metric
    path = root / "pair.mp4"
    result["video"] = probe(path) if check else encode(path, np.concatenate((rgb0, rgb1), axis=2))
    result["video_sha"] = sha(path)
    print(key, result["acceptance"], flush=True)
    return key, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(pool.map(lambda key: one_case(key, check), CASES))
    target = RUN / "scope" / "scores.json"
    rows = []
    for key in results:
        rgb = np.load(target.parent / key / "scope" / "rgb.npy", mmap_mode="r")
        rows.append(np.concatenate([rgb[i] for i in (4, 20, 40, 60)], axis=1))
    contact = np.concatenate(rows, axis=0)
    preview = target.with_name("contact.png")
    probe_dir = RUN / "probe"
    panels = []
    for source in ("day", "night"):
        panes = [np.load(probe_dir / f"{source}-{arm}.npy", mmap_mode="r")[8]
                 for arm in ("full", "outside", "no_reader", "road")]
        panels.append(np.hstack(panes))
    # Display thumbnail only. Metrics always use native resolution.
    review = Image.fromarray(np.vstack(panels)).resize((1120, 320), Image.Resampling.BICUBIC)
    if check:
        assert read(target) == results, "Mismatch on post-hoc replay"
        with Image.open(preview) as image:
            np.testing.assert_array_equal(contact, np.asarray(image))
        with Image.open(probe_dir / "review.png") as image:
            np.testing.assert_array_equal(np.asarray(review), np.asarray(image))
    else:
        Image.fromarray(contact).save(preview)
        review.save(probe_dir / "review.png")
        target.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
