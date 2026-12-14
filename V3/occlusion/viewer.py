"""Build a fully offline 47-window comparison with the sealed smooth run.
python3 -B -m V3.occlusion.viewer ARM [--check]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path
from statistics import mean
import json
import os
import re

import numpy as np

from V3.evaluate import ROOT, read, require, sha
from V3.late import viewer as previous
from .evidence import REVIEW
from .media import media

RUN = ROOT / "runs/v3-occlusion-20261214"
REFERENCE = previous.RUN
LAYOUT = Path(__file__).with_suffix(".tpl")
LIMITS = (.50, .55, .60, .70)
ARMS = ("baseline", "trial")
CHECKS = {
    "end_matched": "末帧匹配数", "end_route_mean": "末帧行程召回",
    "late_matched": "后四帧匹配数", "late_route_mean": "后四帧行程召回",
    "late_precision": "后四帧查准率", "recall": "全段召回", "hard": "银车末帧重合度",
    "lpips": "画面感知差异", "ssim": "结构相似度", "yaw": "弯道转角跟随误差",
    "coverage": "可测角度覆盖", "full_outside": "全段越界色差", "late_outside": "后四帧越界色差",
    "right_outside": "大右转越界色差", "more_end": "末帧新增匹配", "strict_end": "严格末帧匹配",
    "more_late": "后四帧新增匹配", "late_accuracy": "后四帧查准率",
    "continuity": "相邻连续匹配", "right_color": "大右转越界色差",
    "right_edges": "大右转越界边缘误差", "turn_color": "弯道后四帧越界色差",
}


def compare(folder, key, original, ref, models, check):
    """Re-use the sealed RGB, timing, geometry and detector checks before annotating."""
    example = previous.export(folder, key, original, ref, models, check)
    timings = original["timestamps_s"]
    example["when"] = timings[0]
    example["review"] = []
    for code, title, states, boxes in REVIEW.get(key, []):
        require(len(states) == len(boxes) == 4 and set(states) <= set("VPCU-"),
                "invalid visual review")
        for state, box in zip(states, boxes, strict=True):
            require((state == "-") == (box is None) and (box is None or (
                0 <= box[0] < box[2] <= 448 and 0 <= box[1] < box[3] <= 256)),
                "invalid visual review coordinates")
        example["review"].append(dict(code=code, title=title, states=states, boxes=boxes))
    for i, frame in enumerate(example["frames"]):
        frame["elapsed"] = timings[i+1]-timings[0]
        for side, bundle in models.items():
            row = bundle["windows"][key]["outside"]["frames"][i]
            for region, label in [("metrics", "edge"), ("void_metrics", "voidEdge")]:
                metric = row[region]
                frame[side][label] = None if metric is None else metric[bundle["arm"]]["grad_mae"]
            # The old scorer matches highest overlap first. Raising the threshold
            # removes weak pairs and cannot change the remaining ones.
            hits = frame[side]["pairs"]
            require(all(.5 <= p[2] <= 1 for p in hits) and
                    len(hits) == len({p[0] for p in hits}) == len({p[1] for p in hits}),
                    f"{key}/{i} invalid overlap assignment")
    return example


def summary(cases, keys, side, indices):
    result = previous.summary(cases, keys, side, indices)
    frames = [cases[k]["frames"][i] for k in keys for i in indices]
    pairs = list(chain.from_iterable(f[side]["pairs"] for f in frames))
    result["strict"] = [sum(p[2] >= threshold for p in pairs) for threshold in LIMITS]
    require(result["strict"][0] == result["hits"], "mismatched hits")
    result["pooled"] = result["hits"]/result["total"] if result["total"] else None
    for name in ("edge", "voidEdge"):
        by_trip = {}
        for k in keys:
            row = cases[k]
            vals = [row["frames"][i][side][name] for i in indices]
            if any(v is not None for v in vals):
                by_trip.setdefault(row["route"], []).append(mean(v for v in vals if v is not None))
        result[name] = mean(map(mean, by_trip.values())) if by_trip else None
    return result


def receipt(root, arm, folder, groups, side):
    """Compare the independently reconstructed display totals to the signed-off protocol."""
    source = root/arm/"verdict.json"
    record = read(source)
    require(record["trial"] == arm and not record["partial"]
            and record["passes"] == all(record["checks"].values())
            and record["sha256"]["metrics"] == sha(root/arm/"metrics.json"),
            "incompatible decision report")
    right = groups["large_right"][side]
    values = record["values"][arm]
    require(right["time"][7]["hits"] == values["end"]["matched"]
            and right["late"]["hits"] == values["late"]["matched"]
            and right["late"]["precision"] == values["late"]["precision"]
            and right["late"]["mae"] == values["regions"]["large_right"]["late"]["mae"]
            and right["late"]["edge"] == values["regions"]["large_right"]["late"]["gradients"]
            and groups["curves"][side]["late"]["mae"] == values["regions"]["curves"]["late"]["mae"],
            "different aggregation between decision report and page")
    if root == RUN:
        require(right["time"][7]["strict"][2] == record["vs_smooth"]["end_strict"]
                and record["sha256"]["smooth"] == sha(REFERENCE/"smooth"/"verdict.json")
                and record["sha256"]["plan"] == sha(Path(__file__).with_name("PLAN.md")),
                "protocol or smooth control changed")
    return dict(path=os.path.relpath(source, folder), checks=len(record["checks"]),
                failed=[CHECKS[name] for name, passed in record["checks"].items() if not passed],
                linked=values["late_identity"]["continuous_pairs"],
                opportunities=values["late_identity"]["real_pairs"])


def build(arm, check=False, *, folder=None, trial_root=RUN):
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", arm) and arm not in ("stable", "smooth"),
            "invalid candidate")
    folder = folder or RUN/arm/"viewer"
    require(folder is not None and (trial_root == RUN or RUN not in folder.parents),
            "test data cannot be exported in the study")
    require(not any(p.is_symlink() for p in (RUN, RUN/arm, folder, folder/"frames", folder/"index.html")),
            "linked output")
    real, archive = read(previous.TRUTH), previous.index(read(previous.ARCHIVE))
    models = dict(baseline=previous.evidence(REFERENCE, "smooth", real),
                  trial=previous.evidence(trial_root, arm, real))
    require(len(archive) == 47 and archive.keys() == real["windows"].keys(), "changed window set")
    if not check:
        (folder/"frames").mkdir(parents=True, exist_ok=True)

    def job(k):
        return k, compare(folder, k, archive[k], real["windows"][k], models, check)

    with ThreadPoolExecutor(max_workers=3) as pool:
        cases = dict(pool.map(job, sorted(archive)))
    groups = {}
    for g, (label, count) in previous.SCOPE.items():
        keys = models["baseline"]["groups"][g]["keys"]
        require(len(keys) == len(set(keys)) == count and set(keys) == set(models["trial"]["groups"][g]["keys"]),
                f"wrong cohort {g}")
        groups[g] = dict(keys=keys, label=label, routes=len({cases[k]["route"] for k in keys}))
        for side in ARMS:
            group = models[side]["groups"][g]
            full = summary(cases, keys, side, range(8))
            require(full["hits"] == group["pooled"]["matched"] and full["extra"] == group["pooled"]["extra"]
                    and full["recall"] == group["route_mean"]["recall"]["mean"], "changed weighting")
            groups[g][side] = dict(all=full, late=summary(cases, keys, side, range(4, 8)),
                                   time=[summary(cases, keys, side, [i]) for i in range(8)])
    ref = groups["large_right"]["baseline"]
    require(ref["time"][7]["strict"] == [5, 4, 2, 2] and ref["late"]["strict"] == [20, 18, 13, 6]
            and ref["time"][7]["total"] == 14 and ref["late"]["total"] == 60, "smooth control changed")
    data = dict(cases=cases, groups=groups, arm=arm, times={s:b["time"] for s,b in models.items()},
                links={s:[os.path.relpath(p, folder) for p in b["links"]] for s,b in models.items()})
    data["evidence"] = dict(baseline=receipt(REFERENCE, "smooth", folder, groups, "baseline"),
                            trial=receipt(trial_root, arm, folder, groups, "trial"))
    data["video_sha256"] = media(folder, data, check)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    layout = LAYOUT.read_text()
    require(layout.count("@@DATA@@") == 1, "missing template slot")
    html = layout.replace("@@DATA@@", payload)
    dest = folder/"index.html"
    if check or dest.exists():
        require(dest.read_text(encoding="utf-8") == html, "viewer or media changed")
    else:
        with dest.open("x", encoding="utf-8") as f:
            f.write(html)
    print(dest, "47 paired windows, 376 times, 1128 RGB frames, 752 masks verified", sha(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build(args.arm, args.check)
