"""Recompute paired long-shot diagnostics from lossless RGB only, without model imports."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import fsum
import os
from pathlib import Path
from statistics import mean

import numpy as np

from V2.atlas_views.audit import digest, overlap, read
from V2.atlas_views.geometry import path as camera_path
from V2.atlas_views.inputs import ROOT, RUN, sha
from V2.atlas_views.quality import avg, measure, new_region, ratio, summarize, xy_grid
from V2.atlas_views.report import CASES, gate

EXPERIMENT = ROOT / "runs/v2-atlas-factor-20261209"
ARMS = ("base", "no_pan", "outside", "both")
LOCKED = ("input_sha", "pose_sha", "noise_sha", "start_sha", "feature_sha",
          "seed", "frames", "history", "trajectory", "fps", "first_last_s", "indices")
SCHEDULE = ("steps", "cfg", "chunk", "delay", "clean", "correction", "shift")


def names(args):
    result = [part for arg in args for part in arg.split(",") if part]
    if not result or any(Path(k).name != k or k in (".", "..") for k in result):
        raise ValueError("Expected nonempty case or arm names")
    if len(set(result)) != len(result):
        raise ValueError("Duplicate case or arm")
    return result


def load_inputs(root, source):
    file = root / "inputs" / f"{source}.npz"
    if not file.exists():
        file = RUN / "inputs" / f"{source}.npz"
    with np.load(file, allow_pickle=False) as obs:
        history, intrinsics = obs["rgb"], obs["K"]
    if history.ndim != 4 or not len(history) or history.shape[1:] != (256, 448, 3) or history.dtype != np.uint8:
        raise ValueError(f"Invalid observation history in {file}")
    return history, intrinsics, sha(file)


def verify_arm(folder, meta, ref, rgb, poses, K, history, intrinsics, trajectory):
    for field in LOCKED:
        if meta[field] != ref[field]:
            raise ValueError(f"{folder}: inconsistent {field}")
    for field in SCHEDULE:
        if meta["trace"][field] != ref["trace"][field]:
            raise ValueError(f"{folder}: inconsistent schedule {field}")
    if (meta["frames"] != 61 or meta["fps"] != 10 or meta["first_last_s"] != 6
            or meta["history"] != len(history) or meta["trajectory"] != trajectory):
        raise ValueError(f"{folder}: unexpected capture settings")
    if meta["input_sha"] != digest(history) or not np.array_equal(K, intrinsics):
        raise ValueError(f"{folder}: incorrect history or camera calibration")
    if meta["pose_sha"] != digest(poses) or not np.array_equal(poses, camera_path(trajectory, 61)):
        raise ValueError(f"{folder}: incorrect camera path")
    if rgb.shape != (61, 256, 448, 3) or rgb.dtype != np.uint8 or meta["rgb_sha"] != digest(rgb):
        raise ValueError(f"{folder}: incorrect lossless frames")


def static_errors(rgb, image, K, poses):
    """A static instant under pure rotation. No reference for translated centers."""
    if np.any(poses[:, :3, 3] != 0.):
        return None
    score = overlap(rgb, image, K, poses)
    rows = score["rows"]
    for row in rows:
        if row["coverage"] <= 0.:
            row["error"] = None  # cv2.mean on an empty mask would otherwise return zero.
    def average(subset):
        valid = [r["error"] for r in subset if r["error"] is not None]
        return mean(valid) if valid else None
    score.update(mean=average(rows), first8=average(rows[:8]), last8=average(rows[-8:]),
                 valid=sum(r["error"] is not None for r in rows))
    return score


def angle_summary(rows):
    """Sum relative apparent bearings only for complete sequences. Parallax also moves tracks."""
    if [row["i"] for row in rows] != list(range(1, 61)):
        raise ValueError("Expected consecutive frame pairs 1 to 60")
    measured = [r["lk_yaw_deg"] for r in rows if r["lk_yaw_deg"] is not None]
    return dict(requested_total_deg=fsum(r["requested_yaw_deg"] for r in rows),
                lk_apparent_total_deg=fsum(measured) if len(measured) == 60 else None,
                valid_pairs=len(measured))


def paired_score(candidate, reference, cand_flow, ref_flow, poses, K):
    """Use exactly the same common-mask convention as measure, with another reference."""
    xy = xy_grid(*cand_flow[0][0].shape)
    rows = []
    for old, (cm, ce), (rm, re) in zip(candidate["rows"], cand_flow, ref_flow, strict=True):
        i = old["i"]
        row = dict(old)
        common = cm & rm
        new = new_region(xy, K, poses[0], poses[i])
        for prefix, region in (("", np.ones_like(new)), ("new_", new)):
            mask = common & region
            row["common_" + prefix + "coverage"] = ratio(mask.sum(), region.sum())
            row["common_" + prefix + "warp_mae"] = avg(ce, mask)
            row["baseline_common_" + prefix + "warp_mae"] = avg(re, mask)
        rows.append(row)
    summary, valid = summarize(rows)
    result = dict(summary=summary, valid=valid, rows=rows)
    result["gate"] = gate(result, reference)
    return result


def score_case(root, case, arms, baseline="base"):
    source, trajectory = case.rsplit("-", 1)
    history, intrinsics, input_file_sha = load_inputs(root, source)
    ref = read(root / case / baseline / "result.json")
    results, masks, factors = {}, None, {}
    save_factors = "both" in arms and ("outside" in arms or "no_pan" in arms)
    extra_pair = "aligned" in arms and "adapted" in arms and baseline != "aligned"
    for arm in dict.fromkeys((baseline, *arms)):
        directory = root / case / arm
        meta = read(directory / "result.json")
        rgb, poses, K = (np.load(directory / f, mmap_mode="r", allow_pickle=False)
                         for f in ("rgb.npy", "poses.npy", "K.npy"))
        verify_arm(directory, meta, ref, rgb, poses, K, history, intrinsics, trajectory)
        retain = save_factors and arm in ("no_pan", "outside", "both")
        retain |= extra_pair and arm in ("aligned", "adapted")
        score, saved = measure(rgb, poses, K, masks, store=arm == baseline or retain)
        if arm == baseline:
            masks = saved
        if retain:
            factors[arm] = saved
        score["gate"] = gate(score, results.get(baseline, score))
        score["angles"] = angle_summary(score["rows"])
        score["static_overlap"] = static_errors(rgb, history[-1], K, poses)
        score["input_file_sha"] = input_file_sha
        score["result_sha"] = sha(directory / "result.json")
        results[arm] = score
        print(case, arm, "warp", score["summary"]["common_warp_mae"],
              "gate", score["gate"]["tests"], flush=True)
    if save_factors:
        results["both"]["paired_with"] = {
            reference: paired_score(results["both"], results[reference], factors["both"],
                                    factors[reference], poses, K)
            for reference in ("no_pan", "outside") if reference in factors
        }
    if extra_pair:
        results["adapted"]["paired_with"] = {"aligned": paired_score(
            results["adapted"], results["aligned"], factors["adapted"], factors["aligned"], poses, K)}
    return case, results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=EXPERIMENT)
    p.add_argument("--cases", nargs="+", default=list(CASES))
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--baseline", default="base", help="Evaluated first on the same camera path")
    p.add_argument("--out", type=Path, default=Path("metrics.json"), help="File name relative to root, or absolute path")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", action="store_true", help="Recompute every metric and compare without overwriting")
    args = p.parse_args(argv)
    root = args.root.resolve()
    target = root / args.out if args.out.parent == Path(".") else args.out.resolve()
    cases, arms = names(args.cases), names(args.arms)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = dict(pool.map(lambda key: score_case(root, key, arms, args.baseline), cases))
    if args.check:
        if read(target) != results:
            raise ValueError(f"Recomputed metrics differ from {target}")
    else:
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        tmp.replace(target)
    print("verified" if args.check else "saved", target, len(cases), "cases")


if __name__ == "__main__":
    main()
