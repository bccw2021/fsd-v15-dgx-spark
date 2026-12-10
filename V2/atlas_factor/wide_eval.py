"""Check pure rotation against the held-out portion of the same native exposure.

Native RGB is opened by this offline scorer only. The instantaneous reference
does not establish what happened later or what a translating camera would see.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from V2.atlas_views.audit import digest, read
from V2.atlas_views.inputs import sha
from V2.atlas_views.quality import cv2, gray_grad, norm
from .metrics import ARMS, EXPERIMENT, names, verify_arm

W, H = 448, 256
NATIVE = np.array([[910., 0., 582.], [0., 910., 437.], [0., 0., 1.]])
Y, X = np.indices((H, W), np.float64)
REGIONS = ("overlap", "new", "unknown")
PERIODS = {"all": (1, 60), "first8": (1, 8), "last8": (53, 60),
           "first24": (1, 24), "last36": (25, 60)}
COLORS = {"overlap": (19, 136, 128), "new": (243, 177, 48), "unknown": (40, 48, 61)}
LINES = np.where((((X + Y) // 7) % 2).astype(bool)[..., None],
                 np.array([45, 53, 66], np.uint8), np.array([77, 87, 103], np.uint8))
KERNEL = np.ones((3, 3), np.uint8)


def warp(wide, target_to_source):
    return cv2.warpPerspective(wide, target_to_source, (W, H),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def reference(wide, K, pose):
    if np.any(pose[:3, 3] != 0):
        raise ValueError("A translated camera has no same-center reference")
    rays = pose[:3, :3] @ np.linalg.inv(K)
    native = NATIVE @ rays
    # A pixel is observed only when bilinear sampling stays within the native image.
    z = rays[2, 0]*X + rays[2, 1]*Y + rays[2, 2]
    def within(M, x0, x1, y0, y1):
        u = M[0, 0]*X + M[0, 1]*Y + M[0, 2]
        v = M[1, 0]*X + M[1, 1]*Y + M[1, 2]
        return (z > 0) & (u >= x0*z) & (u <= x1*z) & (v >= y0*z) & (v <= y1*z)
    known = within(native, 0, wide.shape[1]-1, 0, wide.shape[0]-1)
    # Front pixel cells extend half a pixel beyond their centers.
    front = within(K @ rays, -.5, W-.5, -.5, H-.5)
    masks = {"overlap": known & front, "new": known & ~front, "unknown": ~known}
    return warp(wide, native), masks


def checked_source(root, key):
    obs, png = root / "inputs" / (key + ".npz"), root / "wide" / (key + ".png")
    with np.load(obs, allow_pickle=False) as data:
        history, K = data["rgb"], data["K"]
    with Image.open(png) as pic:
        if pic.size != (1164, 874) or pic.mode != "RGB":
            raise ValueError(f"{key}: invalid raw-frame dimensions or color mode")
        wide = np.array(pic)
    hashes = dict(input_sha256=sha(obs), wide_sha256=sha(png), wide_rgb_sha256=digest(wide),
                  history_sha256=digest(history))
    manifest = root / "inputs" / "manifest.json"
    if manifest.exists():
        record = next(row for row in read(manifest)["rows"] if row["key"] == key)
        for k, value in hashes.items():
            if record[k] != value:
                raise ValueError(f"{key}: mismatched {k}")
    if history.ndim != 4 or history.shape[1:] != (H, W, 3) or history.dtype != np.uint8:
        raise ValueError(f"{key}: expected uncompressed front history")
    if not np.array_equal(warp(wide, NATIVE @ np.linalg.inv(K)), history[-1]):
        raise ValueError(f"{key}: native projection differs from observed cutoff")
    return history, K, wide, hashes


def edges(rgb):
    return gray_grad(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))


def compare(image, ref, ref_grad, masks):
    rgb_error = cv2.absdiff(ref, image)
    edge_error = norm(edges(image) - ref_grad)
    result = {}
    for name, mask in masks.items():
        count = int(mask.sum())
        line = dict(pixels=count, coverage=count / (W*H), mae=None, edge_pixels=0, edge_mae=None)
        if name != "unknown" and count:
            valid = mask.astype(np.uint8)
            line["mae"] = mean(cv2.mean(rgb_error, mask=valid)[:3])
            # A 3x3 gradient uses no value from a different region or beyond the image.
            interior = cv2.erode(valid, KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            line["edge_pixels"] = int(interior.sum())
            if line["edge_pixels"]:
                line["edge_mae"] = cv2.mean(edge_error, mask=interior)[0]
        result[name] = line
    return result


def period(rows, start, end):
    data = rows[start-1:end]
    if [r["frame"] for r in data] != list(range(start, end+1)):
        raise ValueError("Nonconsecutive frames")
    out = {}
    for region in REGIONS:
        samples = [r[region] for r in data]
        info = dict(frames=len(samples), pixels=sum(r["pixels"] for r in samples),
                    edge_pixels=sum(r["edge_pixels"] for r in samples),
                    coverage=mean(r["coverage"] for r in samples))
        for prefix in ("", "edge_"):
            key = prefix + "mae"
            values = [r[key] for r in samples if r[key] is not None]
            info[prefix + "valid_frames"] = len(values)
            info[key] = mean(values) if values else None
        out[region] = info
    return out


def panel(ref, masks, predictions):
    view = np.where(masks["unknown"][..., None], LINES, ref)
    mask_view = np.empty_like(ref)
    for region, color in COLORS.items():
        mask_view[masks[region]] = color
    return np.hstack([view, mask_view, *predictions])


def evaluate(root, case, arms, target, check):
    source, trajectory = case.rsplit("-", 1)
    if trajectory not in ("pan_left", "pan_right"):
        raise ValueError(f"{case}: expected a pure pan")
    history, K, wide, hashes = checked_source(root, source)
    first = read(root / case / arms[0] / "result.json")
    outputs, results, panels = {}, {}, []
    for arm in arms:
        directory = root / case / arm
        meta = read(directory / "result.json")
        rgb, poses, k_arm = (np.load(directory / f, mmap_mode="r", allow_pickle=False)
                             for f in ("rgb.npy", "poses.npy", "K.npy"))
        verify_arm(directory, meta, first, rgb, poses, k_arm, history, K, trajectory)
        outputs[arm] = rgb
        results[arm] = dict(rows=[], **hashes, result_sha=sha(directory / "result.json"),
                            cutoff_max_abs_diff=0, pose_sha=meta["pose_sha"], rgb_sha=meta["rgb_sha"])
    for i in range(1, 61):
        ref, masks = reference(wide, K, poses[i])
        grad = edges(ref)
        for arm, rgb in outputs.items():
            results[arm]["rows"].append(dict(frame=i, **compare(rgb[i], ref, grad, masks)))
        if i in (24, 60):
            panels.append(panel(ref, masks, [r[i] for r in outputs.values()]))
    picture = target.with_name(f"{target.stem}-{case}.png")
    contact = np.vstack(panels)
    if check:
        with Image.open(picture) as saved:
            if not np.array_equal(np.asarray(saved), contact):
                raise ValueError(f"{picture}: diagnostic image changed")
    else:
        tmp = picture.with_suffix(f".{os.getpid()}.tmp.png")
        Image.fromarray(contact).save(tmp)
        tmp.replace(picture)
    for arm, result in results.items():
        result.update({label: period(result["rows"], start, end)
                       for label, (start, end) in PERIODS.items()})
        result["panel"] = picture.name
        print(case, arm, "new", result["all"]["new"]["mae"], "overlap",
              result["all"]["overlap"]["mae"], flush=True)
    return case, results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=EXPERIMENT)
    p.add_argument("--cases", nargs="+", default=["day-pan_left", "night-pan_right"])
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--out", type=Path, default=Path("wide.json"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    root = args.root.resolve()
    target = root / args.out if args.out.parent == Path(".") else args.out.resolve()
    cases, arms = names(args.cases), names(args.arms)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        result = dict(pool.map(lambda c: evaluate(root, c, arms, target, args.check), cases))
    if args.check:
        if read(target) != result:
            raise ValueError(f"Recomputed metrics differ from {target}")
    else:
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        tmp.replace(target)
    print("verified" if args.check else "saved", target, len(result), "cases")


if __name__ == "__main__":
    main()
