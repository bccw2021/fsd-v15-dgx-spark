"""CPU-only post hoc yaw audit on the same seven large-turn clips.

python3 -B -m V3.reentry.background [ARM] [--partial] [--check]
No generation imports. No pose or requested motion enters the image estimators.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / ".deps/miniworld-cv"))
import numpy as np
import cv2

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
RUN = ROOT / "runs/v3-reentry-20261214"
OLD = ROOT / "runs/v3-occlusion-20261214"
BASE = ROOT / "runs/v3-continuity-20261214"
TRUTH = ROOT / "runs/v2-joint-20261213"
VEHICLES = ROOT / "runs/v3-memory-20261213/vehicles"
KEYS = tuple(f"curve-{i:02}" for i in (1, 3, 4, 5, 6, 7, 9))
FX, CX = 224 / np.tan(np.radians(19)), 223.5
HEIGHT, WIDTH = 256, 448
RADIUS = 8
BAND = np.zeros((HEIGHT, WIDTH), bool)
BAND[12:80, 12:436] = True


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def mae(a, b):
    return float(abs(np.asarray(a) - b).mean()) if a is not None and b is not None else None


def block(mask, box, padding=0):
    l, t, r, b = box
    mask[max(0, int(t)-padding):max(0, int(np.ceil(b))+padding),
         max(0, int(l)-padding):max(0, int(np.ceil(r))+padding)] = True


def masks(boxes, key, cutoff):
    # Fixed across comparisons, including the historical-only run. A new arm
    # never changes these masks. Check its own box overlap separately.
    cars = np.zeros((9, HEIGHT, WIDTH), bool)
    for l, t, r, b, _ in cutoff["boxes"]:
        block(cars[0], (l - 192, t, r - 192, b))
    for arm in ("real", "stable", "daylight", "relative"):
        for i, detections in enumerate(boxes[arm][key]["frames"], 1):
            for box in detections:
                block(cars[i], box["xyxy"])
    pad = np.stack([cv2.dilate(m.astype("uint8"), np.ones((25, 25), "uint8")) > 0 for m in cars])
    return pad, BAND & ~pad


def project(src, dst):
    a, b = (np.arctan((p[:, 0].astype(float) - CX) / FX) for p in (src, dst))
    return (a + b) * .5, np.degrees(a - b)


def replay_fit(src, dst):
    # Mirror runs/v2-joint-20261213/track.py to expose intermediate samples.
    if len(src) < 12:
        return dict(deg=None, valid=len(src), span=0.)
    x, delta = project(src, dst)
    u = np.column_stack([np.ones_like(x), x])
    sol = np.array([np.median(delta), 0.])
    for _ in range(5):
        d = abs(u @ sol - delta)
        scale = np.clip(2.5 * np.median(d), .15, .85)
        w = 1. / (1 + (d / scale)**2)
        sol = np.linalg.lstsq(w[:, None] * u, w * delta, rcond=None)[0]
    good = abs(u @ sol - delta) <= .85
    span = float(np.ptp(src[good, 0])) if good.any() else 0.
    enough = good.sum() >= max(12, len(src)/2) and span >= 112 and np.isfinite(sol).all()
    return dict(deg=float(sol[0]) if enough else None, valid=int(good.sum()), span=span)


def sensitivity(a, b, m0, m1, saved):
    """Preserve optical flow, change only the points passed to the original estimator."""
    support = np.zeros_like(a)
    support[20:159, 12:436] = 255
    p = cv2.goodFeaturesToTrack(a, 450, .009, 7, mask=support, blockSize=5)
    require(p is not None and len(p) >= 12, "archived corners unavailable")
    kw = dict(winSize=(25, 25), maxLevel=3, minEigThreshold=2e-5,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **kw)
    r, sr, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **kw)
    src, dst, back = [v[:, 0] for v in (p, q, r)]
    good = ((st[:, 0] > 0) & (sr[:, 0] > 0) & (np.linalg.norm(back-src, axis=1) <= 1.)
            & (dst[:, 0] > 5) & (dst[:, 0] < 442) & (dst[:, 1] > 5) & (dst[:, 1] < 184))
    src, dst = src[good], dst[good]
    out = replay_fit(src, dst)
    require(saved["valid"] == out["valid"] and
            (saved["deg"] == out["deg"] or
             (None not in (saved["deg"], out["deg"]) and abs(saved["deg"]-out["deg"]) < 1e-7)),
            f"original tracker did not replay {saved} {out}")
    car = m0[tuple(np.rint(src).astype(int).T[::-1])] | m1[tuple(np.rint(dst).astype(int).T[::-1])]
    raw = project(src, dst)[1]
    out.update(tracks=len(src), removed=int(car.sum()),
               removed_median_deg=float(np.median(raw[car])) if car.any() else None,
               kept_median_deg=float(np.median(raw[~car])) if (~car).any() else None)
    return out, replay_fit(src[~car], dst[~car])


def find_patch(a, b, mask, x, y):
    # Independent non-pyramidal normalized cross-correlation. Search both signs.
    r = RADIUS
    block_a = a[y-r:y+r+1, x-r:x+r+1]
    if block_a.std() < 1.5:
        return None
    l, h = max(r, x-60), min(WIDTH-1-r, x+60)
    t, d = max(r, y-12), min(HEIGHT-1-r, y+12)
    scores = cv2.matchTemplate(b[t-r:d+r+1, l-r:h+r+1], block_a, cv2.TM_CCOEFF_NORMED)
    scores[~mask[t:d+1, l:h+1]] = -2.
    _, peak, _, (ix, iy) = cv2.minMaxLoc(scores)
    if peak < .75 or ix == 0 or ix == h-l:
        return None
    left, right = scores[iy, ix-1], scores[iy, ix+1]
    if min(left, right) < -1.:
        return None
    scores[max(0, iy-2):iy+3, max(0, ix-3):ix+4] = -2.
    if scores.max() > peak-.045:
        return None
    sub = float((right-left) / max(1e-6, 2*(2*peak-right-left)))
    return (l+ix+sub, t+iy)


def independent(a, b, m0, m1):
    # One spatially bounded patch per observation. All accepted patches stay
    # clear of the union of detected boxes, even at t=0 and near the border.
    corners = cv2.goodFeaturesToTrack(a, 180, .003, 8, mask=m0.astype("uint8"), blockSize=5)
    tracks = []
    for x, y in (corners[:, 0].astype(int) if corners is not None else ()):
        q = find_patch(a, b, m1, x, y)
        if q is None:
            continue
        back = find_patch(b, a, m0, round(q[0]), q[1])
        if back is not None and np.hypot(x-back[0], y-back[1]) <= 1.25:
            tracks.append([x, y, *q])
    out = dict(deg=None, candidates=len(corners) if corners is not None else 0,
               tracks=len(tracks), valid=0, span=0., coverage=0.)
    if not tracks:
        return out
    pairs = np.asarray(tracks)
    x, y = project(pairs[:, :2], pairs[:, 2:])
    # Theil-Sen slope of apparent expansion, from separated image points.
    i, j = np.where(x[:, None]-x[None, :] > .10)
    if not len(i):
        return out
    slope = np.median((y[i]-y[j]) / (x[i]-x[j]))
    residual = y - slope*x
    good = abs(residual - np.median(residual)) <= .45
    n = int(good.sum())
    if not n:
        return out
    span = float(np.ptp(pairs[good, 0]))
    out.update(valid=n, span=span, coverage=span / WIDTH)
    if n >= max(8, len(pairs)/2) and span >= 112:
        out.update(deg=float(np.median(residual[good])))
    return out


def summary(steps, request, recorded):
    ok = [s for s in steps if s["deg"] is not None]
    angles = np.cumsum([s["deg"] for s in ok]).tolist() if len(ok) == 8 else None
    return dict(steps=steps, pairs=len(ok), valid_points=sum(s["valid"] for s in ok),
                median_span_fraction=float(np.median([s["span"] for s in ok])/WIDTH) if ok else None,
                angles_deg=angles, request_mae_deg=mae(angles, request), pose_mae_deg=mae(angles, recorded))


def global_shift(gray, support, request, recorded):
    # Additional post hoc test for sparse landmarks. No LK tracks or vehicle area.
    # Rectify the common upper strip to cylindrical rays (690 pixels/radian).
    # A horizontal pure turn becomes a translation. Skip obstructed strips.
    theta = (np.arange(428, dtype=np.float32)-213.5)/690
    y = 127.5 + (np.arange(19, 74, dtype=np.float32)[:, None]-127.5)/np.cos(theta[None, :])
    x = np.broadcast_to(CX + FX*np.tan(theta), y.shape).astype(np.float32)
    if not support[:, 12:74, 12:436].all():
        return dict(pairs=0, steps=[], reason="obstructed", request_mae_deg=None, pose_mae_deg=None)
    strips = []
    for im in gray:
        strip = cv2.remap(im, x, y, cv2.INTER_LINEAR).astype(np.float32)
        strips.append(strip - cv2.GaussianBlur(strip, (0, 0), 4.))
    steps = []
    for a, b in zip(strips, strips[1:]):
        template = a[8:-8, 60:-60]
        scores = cv2.matchTemplate(b, template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (ix, iy) = cv2.minMaxLoc(scores)
        delta = deg = None
        if 0 < ix < 120 and 0 < iy < 16:
            left, right = scores[iy, ix-1], scores[iy, ix+1]
            offset = float((right-left) / max(1e-6, 2*(2*peak-left-right)))
            scores[:, max(0, ix-4):ix+5] = -2.
            delta = peak - float(scores.max())
            if peak >= .35 and delta >= .08:
                deg = float(np.degrees((60-ix-offset)/690))
        steps.append(dict(deg=deg, peak=peak, gap=delta, vertical_px=iy-8, samples=template.size))
    n = sum(s["deg"] is not None for s in steps)
    angles = np.cumsum([s["deg"] for s in steps]).tolist() if n == 8 else None
    return dict(pairs=n, steps=steps, angles_deg=angles, request_mae_deg=mae(angles, request),
                pose_mae_deg=mae(angles, recorded))


def measure(rgb, pad, support, replay, request, recorded):
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in rgb]
    original, filtered, patches = [], [], []
    for i, (a, b) in enumerate(zip(gray, gray[1:])):
        raw, masked = sensitivity(a, b, pad[i], pad[i+1], replay["steps"][i])
        original.append(raw)
        filtered.append(masked)
        patches.append(independent(a, b, support[i], support[i+1]))
    estimates = {method: summary(steps, request, recorded) for method, steps in
                 zip(("original", "masked_refit", "patches"), (original, filtered, patches))}
    estimates["strip"] = global_shift(gray, support, request, recorded)
    return estimates


def run(arm=None, partial=False):
    hashes = {}

    def read(path):
        data = path.read_bytes()
        hashes[str(path.relative_to(ROOT))] = digest(data)
        return json.loads(data)

    recorded = read(TRUTH / "score.json")
    require(recorded["K"][0] == [FX, 0., CX], "intrinsics changed")
    rows = {w["key"]: w for w in recorded["curves"]["windows"]}
    sources = dict(stable=(BASE, False), daylight=(OLD, False), relative=(OLD, True))
    if arm:
        require(re.fullmatch("[A-Za-z][A-Za-z0-9_]*", arm) and arm not in (*sources, "real", "historical"),
                "choose a different trial name")
        sources[arm] = (RUN, partial)
    metrics = {}
    boxes = dict(real=read(VEHICLES / "truth-boxes.json")["windows"])
    for name, (base, preview) in sources.items():
        score = read(base / name / ("partial.json" if preview else "metrics.json"))
        require(score["arm"] == name and score["partial"] == preview and set(score["active"]) == set(KEYS),
                f"cohort mismatch {name}")
        metrics[name] = {w["key"]: w for w in score["windows"]}
        suffix = "-partial" if preview else ""
        boxes[name] = read(base / "vehicles" / f"{name}{suffix}-boxes.json")["windows"]
    results = {}
    for key in KEYS:
        row, ref = rows[key], metrics["stable"][key]
        goal, pose = ref["request_deg"], row["recorded"]["yaw_right_deg"]
        cutoff = read(VEHICLES / f"cutoff-{key}.json")
        require(cutoff["shape"] == [256, 832, 3] and row["raw_frame_indices"][0] == cutoff["frame"] == ref["cutoff"]
                and row["route"] == ref["route"], f"cutoff mismatch {key}")
        pad, support = masks(boxes, key, cutoff)
        out = dict(route=row["route"], cutoff=ref["cutoff"], request_deg=goal, recorded_deg=pose,
                   request_pose_mae_deg=mae(goal, pose), mask_sha256=digest(support),
                   valid_fraction_of_band=support[:, BAND].mean(1).tolist(), versions={})
        results[key] = out
        for name, det in boxes.items():
            w = metrics[name][key] if name != "real" else ref
            is_real = name == "real"
            path = TRUTH / "truth" / (key+".npy") if is_real else sources[name][0] / name / key / "rgb.npy"
            rgb = np.load(path, allow_pickle=False)
            require(rgb.shape == (9, HEIGHT, WIDTH, 3) and rgb.dtype == np.uint8 and
                    digest(rgb) == det[key]["digest"] == w["truth_sha256" if is_real else "rgb_sha256"]
                    and w["truth_sha256"] == row["truth_sha256"] and w["request_deg"] == goal
                    and ref["input_sha256"] == w["input_sha256"] and len(det[key]["frames"]) == 8
                    and row["route"] == det[key]["route"] == w["route"], f"input mismatch {key} {name}")
            own = np.zeros_like(support)
            for t, detections in enumerate(det[key]["frames"], 1):
                for box in detections:
                    block(own[t], box["xyxy"], RADIUS+1)
            require(not (support & own).any(), f"new vehicle touches fixed patch support {name} {key}")
            estimates = measure(rgb, pad, support, w["flow"][name], goal, pose)
            out["versions"][name] = dict(rgb_sha256=digest(rgb), **estimates)
        print(key, {name: [round(v[m]["request_mae_deg"], 4) if v[m]["pairs"] == 8 else None
                           for m in ("original", "masked_refit", "patches", "strip")]
                    for name, v in out["versions"].items()}, flush=True)

    return dict(device="CPU", python=sys.version.split()[0], opencv=cv2.__version__, numpy=np.__version__,
                eligibility=False, source_sha256=hashes, arm=arm, partial=partial, windows=results)


def chart():
    """Compare the same steps in two diagnostics, and requested versus observed yaw."""
    def load(name):
        return json.loads((RUN/"background"/f"{name}-partial.json").read_text())["windows"]

    first, second = load("anchor"), load("joint")
    w = first["curve-05"]
    j = second["curve-05"]
    require(w["mask_sha256"] == j["mask_sha256"] and w["request_deg"] == j["request_deg"], "mixed cohort")
    curves = {**w["versions"], "joint": j["versions"]["joint"]}
    data = ['<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="420" viewBox="0 0 1110 420">',
            '<rect width="1110" height="420" fill="#f7fafc"/>',
            '<g font-family="Noto Sans CJK SC, sans-serif" fill="#142335" font-size="14">']
    colors = {"anchor": "#047767", "joint": "#be6018", "daylight": "#315cb5",
              "实拍": "#a82d55", "请求": "#162335", "记录姿态": "#946338"}
    for i, (name, color) in enumerate(colors.items()):
        x = 54 + i * 170
        data.append(f'<text x="{x}" y="40" fill="{color}" font-size="17" font-weight="bold">● {name}</text>')
    for panel, method in enumerate(("original", "strip", "pose")):
        x0 = 55 + 365*panel
        title = ("05　原验收光流", "05　上方背景条带", "07　背景与请求、记录姿态")[panel]
        data.append(f'<text x="{x0}" y="85" font-size="18" font-weight="bold">{title}</text>')
        if method != "pose":
            series = {name: [s["deg"] for s in curves[source][method]["steps"]]
                      for name, source in (("实拍", "real"), ("joint", "joint"),
                                           ("daylight", "daylight"), ("anchor", "anchor"))}
            limits = [2.3, 2.6, 2.9, 3.2, 3.5]
        else:
            w = first["curve-07"]
            series = {"实拍": [s["deg"] for s in w["versions"]["real"]["strip"]["steps"]],
                      "anchor": [s["deg"] for s in w["versions"]["anchor"]["strip"]["steps"]],
                      "记录姿态": np.diff([0.] + w["recorded_deg"])}
            limits = [1.5, 2., 2.5, 3., 3.5]
        series["请求"] = np.diff([0.] + w["request_deg"])
        for i, tick in enumerate(limits):
            y = 324-52*i
            data.append(f'<text x="{x0-8}" y="{y+5}" text-anchor="end">{tick:.1f}°</text>')
            data.append(f'<path d="M{x0} {y}h280" stroke="#d6dde6" fill="none"/>')
        for i in range(8):
            data.append(f'<text x="{x0+40*i}" y="350" text-anchor="middle">0.{i+1}</text>')
        for name, values in series.items():
            previous = None
            for i, value in enumerate(values):
                if value is None:
                    previous = None
                    continue
                x, y = x0 + 40*i, 324-208*(value-limits[0])/(limits[-1]-limits[0])
                color = colors[name]
                if previous:
                    dash = ' stroke-dasharray="4 4"' if name == "请求" else ""
                    data.append(f'<path d="M{previous} L{x} {y:.2f}" stroke="{color}" stroke-width="2.3"{dash}/>')
                data.append(f'<circle cx="{x}" cy="{y:.2f}" r="2.9" fill="{color}"/>')
                previous = f"{x} {y:.2f}"
    data.append('<text x="55" y="395">横轴为预测时间（秒）。纵轴为每 0.1 秒右转的角度。缺测处断开。数据来自同一行程的 05 和 07 两窗。</text></g></svg>')
    return "\n".join(data) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", nargs="?")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--chart", action="store_true", help="plot the saved joint and anchor previews")
    args = parser.parse_args()
    require(args.arm or not args.partial, "--partial needs an arm")
    if args.chart:
        require(not args.arm, "--chart uses fixed preview files")
        path = RUN / "background" / "angles.svg"
        data = chart()
    else:
        results = run(args.arm, args.partial)
        stem = (args.arm or "historical") + ("-partial" if args.partial else "")
        path = RUN / "background" / (stem + ".json")
        data = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.check:
        require(path.read_text() == data, f"changed audit {path}")
    else:
        path.parent.mkdir(exist_ok=True)
        with path.open("x") as f:
            f.write(data)
    print("checked" if args.check else "wrote", path)


if __name__ == "__main__":
    main()
