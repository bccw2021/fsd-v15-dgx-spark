"""从匿名逐窗记录复算 README 数字。只复核汇总，不运行模型、图像评分器或检测器。"""
import argparse
from collections import defaultdict
import hashlib
from itertools import count
import json
import math
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "docs/figures/v4/results.json"
FILES = {
    "repeat": "runs/v3-flashrender-20261213/replay/scores.json",
    "v3": "runs/v4-control-20261214/anchor/score47.json",
    "v4": "runs/v4-recover-20261214/cruise/score47.json",
    "driving": "runs/v4-control-20261214/driving.json",
    "timing": "runs/v4-stream-20261221/fast/audit.json",
}
IMAGE = ("ssim", "lpips", "psnr_db")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def extract():
    """Only used with the original local experiment bundle."""
    sources, tables, lpips = {}, {}, {}
    for name, path in FILES.items():
        raw = (ROOT / path).read_bytes()
        sources[path] = hashlib.sha256(raw).hexdigest()
        report = json.loads(raw)
        windows = report["windows"]
        if name in ("repeat", "v3", "v4"):
            lpips[name] = report["lpips"]
        if name in ("v3", "v4"):
            require(not report["noncausal"], path)
        if name == "timing":
            require(report["paired_pass"] and report["checks"]["equivalent"], "Stream 等价核查失败")
        if name == "v4":
            right = set(report["groups"]["large_right"]["keys"])
        rows = windows.values() if isinstance(windows, dict) else windows
        tables[name] = {w["key"]: w for w in rows}
        require(len(windows) == len(tables[name]) == 47, path)
    keys = tables["v3"]
    require(lpips["repeat"] == lpips["v3"] == lpips["v4"], "画质评分配置不一致")
    require(all(t.keys() == keys.keys() for t in tables.values()), "原始记录的窗口不一致")
    trips, days, result = {}, {}, []
    road_index = count()
    for key in sorted(keys):
        a, b, drive, timing = [tables[k][key] for k in ("v3", "v4", "driving", "timing")]
        baseline = tables["repeat"][key]
        require(len({(w["route"], w["cutoff"]) for w in (a, b, drive, timing, baseline)}) == 1, key)
        require(all(a[k] == baseline[k] for k in ("input_sha256", "truth_sha256")), key)
        require(all(a[k] == b[k] for k in ("input_sha256", "truth_sha256", "request_deg")), key)
        require(drive["selected"] == max(range(3), key=drive["scores"].__getitem__), key)
        require(drive["candidate_errors_m"][drive["selected"]] == drive["top1_errors_m"], key)
        day = a["route"].split("|")[-1][:10]
        row = {
            "id": key if key.startswith("curve-") else f"road-{next(road_index):02d}",
            "trip": trips.setdefault(a["route"], len(trips)+1),
            "day": days.setdefault(day, len(days)+1),
            "large_right": key in right,
            "real": [x["real"] for x in a["vehicle"]],
        }
        frames = baseline["images"]["repeat"]["frames"]
        require(len(frames) == 8, key)
        row["repeat"] = [fmean(x[k] for x in frames) for k in IMAGE]
        for label, src in (("v3", a), ("v4", b)):
            frames = src["images"]["frames"]
            boxes = src["vehicle"]
            require(len(frames) == 8 and [x["t"] for x in boxes] == list(range(1, 9)), key)
            require(row["real"] == [x["real"] for x in boxes], key)
            row[label] = [fmean(x[k] for x in frames) for k in IMAGE]
            row[label+"_lpips"] = [x["lpips"] for x in frames]
            row[label+"_matches"] = [x["matched"] for x in boxes]
            row[label+"_strict_end"] = sum(p["overlap"] >= .60 for p in boxes[-1]["pairs"])
        row["top1_m"] = drive["top1_errors_m"]
        row["constant_m"] = drive["baseline_errors_m"]
        row["oracle_m"] = min(drive["candidate_errors_m"], key=fmean)
        for arm in ("base", "fast"):
            t = timing["seconds"][arm]
            require(not timing[arm]["failed"] and t["first1"] == t["first4"], key)
            row[arm+"_s"] = [t["first4"], t["total"]]
        result.append(row)
    return {
        "sources_sha256": sources,
        "scope": "comma2k19 单前视开发回放。trip、day 分别为匿名行程和日期序号。",
        "v3_v4": "repeat（重复截止帧）、V3 anchor 与 V4 Cruise 的八帧均值，按 SSIM、LPIPS、PSNR (dB) 排列。另列逐帧 LPIPS。Stream 输出与 Cruise 相同。",
        "vehicles": "real 和 matches 分别为 +0.1 至 +0.8 秒逐帧实拍框和匹配框数。IoU ≥ 0.50，strict_end 为末帧 IoU ≥ 0.60。",
        "driving": "top1_m、constant_m、oracle_m 分别为首选、恒速直行、按真值选最小 ADE 的逐点距离误差，单位米。从 +0.5 至 +4 秒，每 0.5 秒一点。",
        "timing": "base_s 和 fast_s 比较 V4 Cruise 原版与优化版。依次为前四帧、八帧到 CPU 的秒数，含归档检测与关联耗时。",
        "windows": result,
    }


def trip_mean(rows, metric):
    trips = defaultdict(list)
    for row in rows:
        trips[row["trip"]].append(metric(row))
    return fmean(fmean(v) for v in trips.values())


def p95(values):
    ordered = sorted(values)
    offset = .95 * (len(values)-1)
    i = int(offset)
    return ordered[i] + (offset-i) * (ordered[i+1]-ordered[i])


def summarize(rows):
    require(len(rows) == len({r["id"] for r in rows}) == 47, "需要 47 个不同窗口")
    require(len({r["trip"] for r in rows}) == 24 and len({r["day"] for r in rows}) == 19, "行程或日期缺失")
    require(sum(r["id"].startswith("curve-") for r in rows) == 24 and sum(r["large_right"] for r in rows) == 5,
            "弯道子集错误")
    for r in rows:
        for k in ("real", "v3_matches", "v4_matches", "top1_m", "constant_m", "oracle_m", "v3_lpips", "v4_lpips"):
            require(len(r[k]) == 8 and all(math.isfinite(n) and n >= 0 for n in r[k]), r["id"])
        require(fmean(r["oracle_m"]) <= fmean(r["top1_m"]), r["id"])
        for arm in ("repeat", "v3", "v4"):
            require(len(r[arm]) == 3 and all(map(math.isfinite, r[arm])), r["id"])
        for arm in ("v3", "v4"):
            require(math.isclose(fmean(r[arm+"_lpips"]), r[arm][1]), r["id"])
            require(all(type(n) is int and type(t) is int and n <= t
                        for n, t in zip(r[arm+"_matches"], r["real"])), r["id"])
            require(0 <= r[arm+"_strict_end"] <= r[arm+"_matches"][-1], r["id"])
        for arm in ("base_s", "fast_s"):
            first, total = r[arm]
            require(0 < first <= total < math.inf, r["id"])
    print("47 窗，24 趟，19 个日期。画质和驾驶按行程等权，车辆逐帧汇总，计时按窗口统计。")
    for scope, group in (("全部", rows), ("弯道", [r for r in rows if r["id"].startswith("curve-")])):
        for arm in ("repeat", "v3", "v4"):
            means = [trip_mean(group, lambda r: r[arm][i]) for i in range(3)]
            print(f"{scope} {len(group)} 窗 {arm}   SSIM {means[0]:.6f}   LPIPS {means[1]:.6f}   PSNR {means[2]:.4f} dB")
    for scope, group in (("全部", rows), ("大右转", [r for r in rows if r["large_right"]])):
        for arm in ("v3", "v4"):
            counts = []
            for start in (0, 4, 7):
                hits = sum(sum(r[arm+"_matches"][start:]) for r in group)
                total = sum(sum(r["real"][start:]) for r in group)
                counts.append(f"{hits}/{total}")
            strict = sum(r[arm+"_strict_end"] for r in group)
            print(f"{scope} {arm}   八帧 {counts[0]}   后四帧 {counts[1]}   末帧 {counts[2]}   严格末帧 {strict}/{total}")
    for arm in ("v3", "v4"):
        lpips = [trip_mean(rows, lambda r: r[arm+"_lpips"][i]) for i in range(8)]
        rates = [
            sum(r[arm+"_matches"][i] for r in rows) / sum(r["real"][i] for r in rows)
            for i in range(8)
        ]
        print(arm, "逐帧 LPIPS", *(f"{x:.3f}" for x in lpips))
        print(arm, "逐帧匹配率", *(f"{x:.1%}" for x in rates))
    for mode in ("top1_m", "constant_m", "oracle_m"):
        ade = trip_mean(rows, lambda r: fmean(r[mode]))
        fde = trip_mean(rows, lambda r: r[mode][-1])
        print(f"{mode}   ADE {ade:.3f} m   FDE {fde:.3f} m")
    for arm in ("base_s", "fast_s"):
        for i, batch in enumerate(("首帧及前四帧", "完整八帧")):
            times = [r[arm][i] for r in rows]
            print(f"{arm} {batch}   中位数 {median(times):.3f} s   P95 {p95(times):.3f} s")
        for index, limit in ((0, .1), (0, .4), (1, .8)):
            print(f"{arm} 早于 {limit} 秒   {sum(r[arm][index] < limit for r in rows)}/{len(rows)}")
    old, new = (median(r[k][1] for r in rows) for k in ("base_s", "fast_s"))
    print(f"八帧耗时中位数缩短 {1-new/old:.1%}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", action="store_true", help="对照本机 runs 内原始记录及其 SHA-256")
    args = cli.parse_args()
    public = json.loads(PUBLIC.read_text(encoding="utf-8"))
    if args.source:
        require(public == extract(), "摘录或原始记录发生变化")
        print(f"本机 {len(FILES)} 份原始记录与公开摘录一致。")
    summarize(public["windows"])
