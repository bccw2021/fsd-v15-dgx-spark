"""Score completed V3 turn experiments on the host CPU. Never called by the predictor.

Run from the repository root. Order matters since each comparison reuses the preceding
arm's *sealed predictions*, never the preceding arm's mask as a prediction input.
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 -B -m V3.turn.score mask search tuned
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np

from V3 import evaluate as e
from V3.evaluate import average, pixels, read, require, sha
from V3.revision import score as old
from V3.viewer import digest as rgb_digest

RUN = e.ROOT / "runs/v3-turn-20261213"
ARMS = ("mask", "search", "tuned", "sensor")
PREVIOUS = {
    "aligned": "9c93f1a52a2c094be5536f0e2b4bf943f462eb1a83e0c5b69940f7e7274db842",
    "memory": "b1a5ca31f68fdfcee54cdb7b560204c80443e4676fa6e14b73a885a8bb1cc5b5",
}
MASK_SHAPE = (8, *e.VIDEO[1:3])


def snapshot(root):
    files = old.snapshot(root)
    for key, hashes in files.items():
        folder = root / key
        hashes["masks.npz"] = sha(folder / "masks.npz")
        hashes["draft.npy"] = sha(folder / "draft.npy")
    return files


def masks(path, arm):
    with np.load(path / "masks.npz", allow_pickle=False) as archive:
        parts = {name: archive[name] for name in ("outside", "retrieved", "current", "void")}
    require(all(m.dtype == np.bool_ and m.shape == MASK_SHAPE for m in parts.values()),
            f"{path} invalid mask dtype or shape")
    outside, retrieved, current, void = parts.values()
    require(not (retrieved & ~outside).any(), f"{path} retrieved pixels outside missing region")
    require(arm != "mask" or not (retrieved | current).any(), f"{path} retrieval in mask-only control")
    require(np.array_equal(retrieved.astype("uint8") + current + void, outside),
            f"{path} outside must be exactly partitioned by current/retrieved/void")
    return parts


def regions(clips, truth, outside, retrieved, current, void):
    """Compute RGB errors at common target coordinates. Do not erode narrow or disconnected masks.

    err(x+1)-err(x) equals the discrepancy in signed gradients. Use the inward
    neighbour at the right/bottom edge. A neighbour may be outside the region.
    """
    frames = []
    for t, (support, recovered) in enumerate(zip(outside, retrieved, strict=True), 1):
        y, x = np.nonzero(support)
        frame = dict(pixels=int(x.size), retrieved_pixels=int(recovered.sum()),
                     current_pixels=int(current[t-1].sum()), void_pixels=int(void[t-1].sum()),
                     metrics=None, retrieved_metrics=None, current_metrics=None, void_metrics=None)
        frames.append(frame)
        if not x.size:
            continue
        subsets = {"metrics": slice(None), "retrieved_metrics": recovered[y, x],
                   "current_metrics": current[t-1, y, x], "void_metrics": void[t-1, y, x]}
        yy = np.where(y + 1 < support.shape[0], y + 1, y - 1)
        xx = np.where(x + 1 < support.shape[1], x + 1, x - 1)
        def gather(rgb):
            return np.stack([rgb[t, y, x], rgb[t, y, xx], rgb[t, yy, x]])
        ref = gather(truth).astype(np.int16)
        for name, rgb in clips.items():
            err = gather(rgb) - ref
            colour = abs(err[0])
            grad = abs(err[1:] - err[0])
            for k, subset in subsets.items():
                if k != "metrics" and not subset.any():
                    continue
                if frame[k] is None:
                    frame[k] = {}
                frame[k][name] = dict(mae=float(colour[subset].mean()), grad_mae=float(grad[:, subset].mean()))
    def frame_average(field):
        return average([f[field] for f in frames if f[field] is not None])
    return dict(frames=frames, valid_frames=sum(f["pixels"] > 0 for f in frames),
                pixels=sum(f["pixels"] for f in frames), retrieved_pixels=sum(f["retrieved_pixels"] for f in frames),
                mean=frame_average("metrics"), retrieved_mean=frame_average("retrieved_metrics"),
                current_pixels=sum(f["current_pixels"] for f in frames), void_pixels=sum(f["void_pixels"] for f in frames),
                current_mean=frame_average("current_metrics"), void_mean=frame_average("void_metrics"))


def regional_summary(rows):
    def summarize(field):
        valid = [w for w in rows if w["outside"][field] is not None]
        return old.paired(valid, lambda w: w["outside"][field])
    result = summarize("mean")
    for name in ("pixels", "retrieved_pixels", "current_pixels", "void_pixels", "valid_frames"):
        result[name] = sum(w["outside"][name] for w in rows)
    result["retrieved"] = summarize("retrieved_mean")
    result["current"] = summarize("current_mean")
    result["void"] = summarize("void_mean")
    result["by_time"] = []
    for t in range(8):
        def frame(w):
            return w["outside"]["frames"][t]
        valid = [w for w in rows if frame(w)["pixels"]]
        rec = old.paired(valid, lambda w: frame(w)["metrics"])
        result["by_time"].append(dict(t=(t+1)/10, route_mean=rec["route_mean"],
            valid_routes=rec["valid_routes"], valid_windows=rec["valid_windows"],
            pixels=sum(frame(w)["pixels"] for w in valid),
            retrieved_pixels=sum(frame(w)["retrieved_pixels"] for w in valid),
            current_pixels=sum(frame(w)["current_pixels"] for w in valid),
            void_pixels=sum(frame(w)["void_pixels"] for w in valid)))
    return result


def comparison(group, rows, arm, ref):
    """Matched angle comparisons, retaining all image samples even when tracking failed."""
    own = group["motion"]["individual"]
    current, base = [set(own[name]["valid_keys"]) for name in (arm, ref)]
    valid = [w for w in rows if w["key"] in current & base]
    pair = old.paired(valid, lambda w: {a: w["stats"][a] for a in (arm, ref, "real")})
    images = group["route_mean"]["images"]
    turn = pair["route_mean"]
    border = group["outside"]["route_mean"]
    full = set(group["keys"]) == {f"curve-{j:02}" for j in range(24)}
    checks = dict(lpips=images[arm]["lpips"] < images[ref]["lpips"],
                  ssim=images[arm]["ssim"] >= images[ref]["ssim"],
                  yaw=turn[arm]["tracking_mae_deg"] <= turn[ref]["tracking_mae_deg"] if turn else None,
                  coverage=base <= current,
                  outside=border[arm]["mae"] < border[ref]["mae"] if border else None)
    checks["passed"] = all(checks.values()) if full else None
    pair.update(lost_keys=sorted(base-current), recovered_keys=sorted(current-base),
                arm_valid=len(current), ref_valid=len(base), eligible=full, checks=checks)
    return pair


def summarize(rows, arm, references):
    names = (arm, *old.CONTROLS, *references)
    out = old.summarize(rows, names)
    # Preserve the original scope for the legacy gates. A failed historical arm
    # must never silently remove an otherwise trackable sample from this scope.
    legacy = old.motion_summary(rows, (arm, *old.CONTROLS))
    legacy["individual"] = out["motion"]["individual"]
    legacy["failed_keys"] = out["motion"]["failed_keys"]
    out["motion"] = legacy
    out["outside"] = regional_summary(rows)
    out["comparisons"] = {ref: comparison(out, rows, arm, ref) for ref in names[1:]}
    return out


def read_controls(root, arm, prev, keys):
    records, digests = {}, {}
    for name in (*PREVIOUS, *ARMS[:ARMS.index(arm)]):
        path = (old.RUN if name in PREVIOUS else root.parent) / name
        source = path / "metrics.json"
        digest = sha(source)
        require(name not in PREVIOUS or digest == PREVIOUS[name], f"{name} old score changed")
        score = read(source)
        require(score["arm"] == name and score["lpips"] == prev["lpips"] and
                score["environment"] == prev["environment"] and score["driver_matches_V3"] == 47,
                f"{name} control model or environment")
        table = {w["key"]: w for w in score["windows"]}
        require(len(table) == len(score["windows"]) == 47 and keys == table.keys(), f"{name} scope")
        records[name] = (path, table, score["files_sha256"])
        digests[str(source.relative_to(e.ROOT))] = digest
    return records, digests


def extend_window(root, arm, row, records):
    key = row["key"]
    path = root / key
    parts = masks(path, arm)
    meta = read(path / "result.json")
    require(meta["masks_sha256"] == sha(path/"masks.npz") and
            meta["draft_sha256"] == rgb_digest(pixels(path/"draft.npy")), f"{path} draft or mask changed")
    require(meta["trace"]["shared"]["mask_counts"] == {k: m.sum((1,2)).tolist() for k,m in parts.items()},
            f"{path} mask pixel counts")
    require(0 <= meta["lookup_s"] <= meta["seconds"]["source"], f"{key} invalid lookup time")
    row["stages_s"][arm]["lookup"] = meta["lookup_s"]
    truth = pixels(e.JOINT / "truth" / f"{key}.npy")
    # old.window verifies the archived reference, cutoff, driver, seed, timing, noise and frame alignment.
    clips = {arm: pixels(path / "rgb.npy"), "V3": pixels(old.PRIOR / key / "rgb.npy"),
             "I": pixels(e.I / "cases" / key / "rgb.npy"), "repeat": np.broadcast_to(truth[0], truth.shape)}
    for name, (folder, windows, files) in records.items():
        ref = windows[key]
        other = folder / key
        require(all(ref[k] == row[k] for k in ("key", "request_deg", "truth_sha256", "cutoff",
                                               "input_sha256", "source", "route")), f"{key} unpaired {name}")
        for f, digest in files[key].items():
            require(sha(other / f) == digest, f"{key} {name} changed {f}")
        baseline = read(other / "result.json")
        require(meta["trace"]["camera_hashes"] == baseline["trace"]["camera_hashes"],
                f"{key} {name} changed camera")
        if name in ARMS:
            base_parts = masks(other, name)
            require(np.array_equal(parts["outside"], base_parts["outside"]), f"{key} changed outside mask")
            if name == "search" and arm == "tuned":
                require(all(np.array_equal(parts[k],base_parts[k]) for k in parts) and
                        meta["draft_sha256"] == baseline["draft_sha256"] and
                        meta["trace"]["source_sha256"] == baseline["trace"]["source_sha256"],
                        f"{key} changed retrieval or source between search and tuned")
            if name == "tuned" and arm == "sensor":
                inc=parts["current"] & ~base_parts["current"]
                keep=~base_parts["void"]
                require(meta["tuning"]==baseline["tuning"] and
                        np.array_equal(parts["retrieved"],base_parts["retrieved"]) and
                        not (base_parts["current"] & ~parts["current"]).any() and
                        np.array_equal(pixels(path/"draft.npy")[1:][keep],pixels(other/"draft.npy")[1:][keep]) and
                        inc.sum((1,2)).tolist()==meta["vertical"]["added"],
                        f"{key} supplemental input changed supported samples")
        clips[name] = pixels(other / "rgb.npy")
        for field in ("images", "stats", "flow", "seconds", "stages_s"):
            row[field][name] = ref[field][name]
        # Extend per-frame legacy proxy diagnostics without redefining the proxy.
        for frame, earlier in zip(row["edge_proxy"]["frames"], ref["edge_proxy"]["frames"], strict=True):
            require(frame["columns"] == earlier["columns"], "proxy changed")
            if frame["mae"] is not None:
                frame["mae"][name] = earlier["mae"][name]
        if row["edge_proxy"]["mean"] is not None:
            row["edge_proxy"]["mean"][name] = ref["edge_proxy"]["mean"][name]
    row["outside"] = regions(clips, truth, **parts)
    return row


def evaluate(root, arm):
    require(arm in ARMS, f"unknown arm {arm}")
    files = snapshot(root)
    manifest = read(root.parent / f"{arm}-complete.json")
    require(manifest["arm"] == arm and set(manifest["keys"]) == set(files) and
            bool(manifest["tuning"]) == (arm in ("tuned","sensor")), "prediction manifest mismatch")
    for filename, digest in manifest["code"].items():
        require(sha(Path(__file__).parent / filename) == digest, f"prediction code changed {filename}")
    for key in files:
        meta = read(root / key / "result.json")
        require(meta["code"] == manifest["code"] and meta["tuning"] == manifest["tuning"], f"{key} mixture")
    prev = old.archive(files)
    require(len(files) == 47 and set(files) == set(prev["keys"]), "expected all 47 frozen windows")
    controls, sealed = read_controls(root, arm, prev, files.keys())
    replay, track = old.metrics()
    lp, identity = old.perceptual()
    require(lp is not None and identity == prev["lpips"], "changed LPIPS")
    env = dict(device="CPU", python=platform.python_version(), numpy=np.__version__,
               torch=replay.torch.__version__, opencv=track.cv2.__version__)
    require(env == prev["environment"], "changed environment")
    jobs = {j["key"]: j for j in read(e.I / "gpu.json")}
    rows = []
    for w in prev["windows"]:
        row = old.window(root/w["key"], arm, w, prev["protocol"]["K"], jobs[w["key"]])
        rows.append(extend_window(root, arm, row, controls))
        print(arm, f"{len(rows)}/47", w["key"], "LPIPS", round(row["images"][arm]["mean"]["lpips"], 5),
              "outside", row["outside"]["pixels"], "retrieved", row["outside"]["retrieved_pixels"], flush=True)
    require(len(rows) == 47 and files == snapshot(root), "changing replay")
    require(all(sha(e.ROOT / path) == value for path, value in sealed.items()), "control changed")
    out = summarize(rows, arm, controls)
    groups = {g: summarize([w for w in rows if w["key"] in prev["groups"][g]["keys"]], arm, controls)
              for g in ("original", "curves")}
    sources = (*old.SEALED, Path(old.__file__).resolve(), Path(__file__).resolve(), root.parent/f"{arm}-complete.json")
    out.update(arm=arm, inference=manifest, arms=(arm, *old.CONTROLS, *controls), groups=groups,
               gates=old.gates(groups["curves"], arm), windows=rows,
               driver_matches_V3=len(rows), environment=env, lpips=identity, files_sha256=files,
               source_sha256={**prev["source_sha256"], **sealed,
                              **{str(p.relative_to(e.ROOT)): sha(p) for p in sources}})
    out["protocol"] = dict(
        video="448×256 RGB，仅 +0.1 至 +0.8 秒。先按帧、窗、行程依次等权平均。末帧另列。",
        motion="motion 为本方案、首版、V2 I、重复帧和实拍共同可测。comparisons 单独取每对方案与实拍的交集。跟踪失败只排除角度，不排除画质。",
        outside="固定当前宽图越界点。与实际行驶录像的 RGB 绝对差，0 到 255。梯度误差为水平与竖直有符号差分之差的绝对值，单位为码值每像素。取右邻和下邻，最右列和最底行取反向相邻点。空区不计入均值。按截止图补偿、历史恢复与仍无来源细分。越界不等于真实遮挡。",
        gates="gates 保留旧口径。comparisons 额外要求越界色差严格下降，完整保留对照的可测窗口。只判定完整弯道组。",
        latency="单窗总秒数取中位数及 P95，旧记录使用各自时钟，不含浏览器发布。",
        seed=17, K=prev["protocol"]["K"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=ARMS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for arm in args.arms:
        root = RUN / arm
        out = evaluate(root, arm)
        dest = root / "metrics.json"
        data = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.check:
            require(dest.read_text(encoding="utf-8") == data, f"{arm} metrics changed")
        else:
            tmp = dest.with_suffix(".json.tmp")
            tmp.write_text(data, encoding="utf-8")
            tmp.replace(dest)
        print(dest, out["n_windows"], "vs aligned", out["groups"]["curves"]["comparisons"]["aligned"]["checks"])


if __name__ == "__main__":
    main()
