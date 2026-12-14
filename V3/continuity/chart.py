"""Render a fully local paired replay chart. Run python3 -B -m V3.continuity.chart ARM [--check]."""
from __future__ import annotations

import argparse
from collections import defaultdict
from html import escape
import json
import math
import re
from statistics import mean
from xml.etree import ElementTree

from V3.evaluate import ROOT, read, require, sha

RUN = ROOT / "runs/v3-continuity-20261214"
PREV = ROOT / "runs/v3-visibility-20261214"
NAVY, GRAY, TEAL, BLUE = "#112e45", "#475f72", "#007568", "#435fa0"


def recall(report):
    """Average in the same order as vehicle_score.group, with the frame fixed in each column."""
    group = report["groups"]["large_right"]
    windows = [w for w in report["windows"] if w["key"] in group["keys"]]
    require(len(windows) == len(set(group["keys"])) == 5, "need five large right turns")
    series = []
    for i in range(8):
        trips = defaultdict(list)
        boxes = hits = 0
        for w in windows:
            f = w["frames"][i]
            require(f["t"] == i+1 and 0 <= f["matched"] <= f["real"], "unpaired vehicle frame")
            if f["real"]:
                trips[w["route"]].append(f["matched"]/f["real"])
                boxes += f["real"]
                hits += f["matched"]
        summary = group["by_time"][i]
        require(boxes == summary["real"] and hits == summary["matched"]
                and sum(map(len, trips.values())) == summary["with_real"], "vehicle counts differ")
        series.append(dict(real=boxes, windows=summary["with_real"], routes=len(trips),
                           value=100*mean(map(mean, trips.values())) if trips else None))
    return series


def measured(arm):
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", arm) and arm != "object", "invalid arm")
    metrics = read(RUN/arm/"metrics.json")
    require(metrics["arm"] == arm and metrics["eligible"] and not metrics["partial"]
            and metrics["n_windows"] == metrics["driver_matches_V3"] == 47, "incomplete replay")
    curves = metrics["groups"]["curves"]
    outside = curves["outside"]
    require(curves["n_windows"] == 24 and len(outside["by_time"]) == 8, "incomplete curves")
    keys = set(metrics["groups"]["large_right"]["keys"])
    series = []
    for a, folder in [("object", PREV), (arm, RUN)]:
        vehicle_path = folder/"vehicles"/f"{a}-scores.json"
        cars = read(vehicle_path)
        ids = read(RUN/"identity"/f"{a}.json")
        require(metrics["source_sha256"][str(vehicle_path.relative_to(ROOT))] == sha(vehicle_path)
                and cars["arm"] == ids["arm"] == a and not cars.get("partial")
                and {w["key"] for w in ids["windows"]} == set(metrics["keys"])
                and set(cars["groups"]["large_right"]["keys"]) == keys,
                f"mismatched scores for {a}")
        boxes = folder/"vehicles"/f"{a}-boxes.json"
        require(cars["pred_boxes_sha"] == ids["sha256"][str(boxes.relative_to(ROOT))] == sha(boxes),
                f"mismatched detector records for {a}")
        right = cars["groups"]["large_right"]
        counts = ids["groups"]["large_right"]["pooled"]
        pooled = right["pooled"]
        require(counts["matched_boxes"] == pooled["matched"] and counts["real_boxes"] == pooled["real"],
                f"mismatched vehicle totals for {a}")
        mae = []
        for i, frame in enumerate(outside["by_time"], 1):
            require(frame["t"] == i/10, "frame times changed")
            value = frame["route_mean"][a]["mae"] if frame["pixels"] else None
            mae.append(dict(value=value, windows=frame["valid_windows"], routes=frame["valid_routes"],
                            pixels=frame["pixels"]))
        series.append(dict(arm=a, mae=mae, recall=recall(cars), outside=outside["route_mean"][a]["mae"],
                           rate=right["route_mean"]["recall"]["mean"]*100, hits=pooled["matched"],
                           real=pooled["real"], extra=pooled["extra"], latency=metrics["latency_s"][a],
                           continuous=counts["continuous_pairs"], pairs=counts["real_pairs"],
                           end_loss=counts["end_loss"], end_eligible=counts["end_eligible"]))
    before, now = series
    require(all((f["real"], f["windows"], f["routes"]) == (g["real"], g["windows"], g["routes"])
                for f, g in zip(before["recall"], now["recall"], strict=True))
            and before["pairs"] == now["pairs"], "unpaired recall denominator")
    return dict(series=series, passed=metrics["strict_vs_object"]["passed"],
                total_curves=curves["n_routes"], routes=outside["valid_routes"],
                windows=outside["valid_windows"], right_routes=right["routes"],
                tested_routes=right["route_mean"]["recall"]["routes"], tested_windows=right["with_real_windows"])


def figure(data):
    before, now = series = data["series"]
    arm = now["arm"]
    title = f"V3 弯道画质与车辆召回 · object 与 {arm}"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1020" viewBox="0 0 1600 1020" '
           'role="img" aria-labelledby="title desc">',
           f'<title id="title">{escape(title)}</title>',
           '<desc id="desc">图中按时间展示新露出区域色差与车辆召回率。每列下方列出数值、有效窗口数及行程数。</desc>',
           '<metadata>'+escape(json.dumps(data, allow_nan=False, separators=(",", ":")))+'</metadata>',
           '<rect width="1600" height="1020" fill="#eff4f7"/>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" style="font-variant-numeric:tabular-nums">']

    def text(x, y, value, size=18, color=NAVY, align="start", weight=400):
        svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{align}" fill="{color}">{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, color="#d9e2e8", width=1, dash="none"):
        svg.append(f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def marker(x, y, j):
        if j == 0:
            svg.append(f'<rect x="{x-6:.1f}" y="{y-6:.1f}" width="12" height="12" '
                       f'fill="white" stroke="{BLUE}" stroke-width="3"/>')
        else:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{TEAL}" stroke="white" stroke-width="1"/>')

    def panel(x, metric, header, caption, overall):
        percentage = metric == "recall"
        svg.append(f'<rect x="{x}" y="140" width="756" height="559" rx="14" fill="white"/>')
        text(x+24, 179, header, 23, NAVY, weight=700)
        text(x+24, 214, caption, 17, GRAY)
        text(x+733, 179, overall, 22, TEAL, "end", 700)
        highest = max(o["value"] for s in series for o in s[metric] if o["value"] is not None)
        top = 100 if percentage else max(4, math.ceil(highest/4)*4)
        xs = [x+132+i*83 for i in range(8)]

        def py(v):
            return 468-215*v/top

        for tick in range(5):
            value = top*tick/4
            line(xs[0]-26, py(value), xs[-1]+20, py(value))
            text(x+88, py(value)+6, f'{value:g}'+('%' if percentage else ''), 17, GRAY, 'end')
        for j, color in enumerate((BLUE, TEAL)):
            prev = None
            for pos, row in zip(xs, series[j][metric], strict=True):
                if row["value"] is None:
                    prev = None
                    continue
                y = py(row["value"])
                if prev is not None:
                    line(*prev, pos, y, color, 3.5, "9 6" if j == 0 else "none")
                prev = pos, y
            for pos, row in zip(xs, series[j][metric], strict=True):
                if row["value"] is not None:
                    marker(pos, py(row["value"]), j)
        line(x+23, 520, x+733, 520)
        line(x+23, 604, x+733, 604)
        for j, label in enumerate(("时长（秒）", "上轮", "本轮", "窗 / 行程", "实拍框数" if percentage else "千像素")):
            color = (GRAY, BLUE, TEAL, GRAY, GRAY)[j]
            y = (504, 551, 585, 636, 670)[j]
            text(x+24, y, label, 16, color, weight=600)
            for i, pos in enumerate(xs):
                row = series[1 if j == 2 else 0][metric][i]
                v = row["value"]
                unit = "—" if v is None else f"{v:.1f}%" if percentage else f"{v:.2f}"
                cells = (f"+{(i+1)/10:.1f}", unit, unit, f'{row["windows"]} / {row["routes"]}',
                         str(row["real"]) if percentage else f'{row["pixels"]/1000:.1f}')
                text(pos, y, cells[j], 17 if j in (1, 2) else 16, color, "middle", 600 if j == 2 else 400)

    text(38, 49, "V3　弯道新露出区域与车辆召回", 31, weight=700)
    for j, (label, color) in enumerate((("上轮  object", BLUE), (f"本轮  {arm}", TEAL))):
        x = 1000+270*j
        line(x, 39, x+55, 39, color, 3.5, "9 6" if j == 0 else "none")
        marker(x+28, 39, j)
        text(x+72, 46, label, 21, color, weight=600)
    result = "通过" if data["passed"] else "未通过"
    change = now["rate"]-before["rate"]
    contrast = "持平" if abs(change) < .005 else ("提高" if change > 0 else "下降")+f"{abs(change):.2f} 个百分点"
    note = f'相对上轮，严格验收{result}。大右转召回率{contrast}，未配对预测框 {before["extra"]} → {now["extra"]} 个。'
    text(39, 101, note, 22, NAVY, weight=500)
    panel(32, "mae", "新露出区域 RGB 色差（MAE）↓",
          f'24 个弯道窗，{data["total_curves"]} 个行程。有效 {data["windows"]} 窗、{data["routes"]} 个行程。单位为色阶。',
          f'{before["outside"]:.2f} → {now["outside"]:.2f}')
    panel(812, "recall", "大右转车辆召回率 ↑",
          f'5 个大右转窗，{data["right_routes"]} 个行程。有实拍框的 {data["tested_windows"]} 窗、{data["tested_routes"]} 个行程参与计算。',
          f'{before["rate"]:.2f}% → {now["rate"]:.2f}%')
    svg.append('<rect x="32" y="719" width="1536" height="112" rx="14" fill="#122f46"/>')
    metrics = [
        ("大右转连续匹配 / 实拍相邻对", " → ".join(f"{s['continuous']}/{s['pairs']}" for s in series)),
        ("大右转末帧失配 / 可查片段", " → ".join(f"{s['end_loss']}/{s['end_eligible']}" for s in series)),
        ("47 窗全流程中位耗时", " → ".join(f'{s["latency"]["median"]:.3f}' for s in series)+" 秒"),
        ("47 窗全流程 P95 耗时", " → ".join(f'{s["latency"]["p95"]:.3f}' for s in series)+" 秒"),
    ]
    for i, (label, val) in enumerate(metrics):
        x = 62+i*384
        if i:
            line(x-30, 743, x-30, 806, "#38596b")
        text(x, 757, label, 18, "#c2d7e4")
        text(x, 802, val, 26, "#e0fff8", weight=600)
    notes = [
        "新露出区域按投影超出截止宽图（832 × 256）的像素计算。色差为 RGB 通道平均绝对误差。无有效像素或实拍框时，对应指标不计分。",
        "逐帧先按窗计算，再按行程等权。图上方总值先在各窗内平均有效帧，再平均同一行程内的窗口，最后平均行程。框数与相邻对数直接合计。",
        "实拍与生成框按交并比 ≥ 0.50 一对一匹配。相邻两帧都匹配且生成端能独立关联才计为连续。末帧只查实拍持续至 +0.8 秒且此前有匹配的片段。",
        f'comma2k19 重复开发回放，检测框为弱标签，无身份真值。GB10 单窗耗时含实际调用的主机预处理。本轮 {now["latency"]["within_horizon"]} / 47 窗在 0.8 秒内完成。'
    ]
    for i, note in enumerate(notes):
        text(39, 872+i*37, note, 18, GRAY)
    svg.append("</g></svg>\n")
    output = "\n".join(svg)
    ElementTree.fromstring(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    svg = figure(measured(args.arm))
    path = RUN/args.arm/"curves.svg"
    require(not path.is_symlink(), "linked chart")
    if args.check or path.exists():
        require(path.read_text(encoding="utf-8") == svg, "changed chart or scores")
    else:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(svg)
    print(path, sha(path))


if __name__ == "__main__":
    main()
