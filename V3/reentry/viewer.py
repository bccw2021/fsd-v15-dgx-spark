"""Build a fully offline 47-window comparison with the sealed daylight run.
python3 -B -m V3.reentry.viewer ARM [--check]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import re

from V3.evaluate import ROOT, read, require, sha
from V3.late import viewer as previous
from V3.occlusion import viewer as sealed
from V3.occlusion.evidence import probe
from .media import media

RUN = ROOT / "runs/v3-reentry-20261214"
REFERENCE = sealed.RUN
LAYOUT = Path(__file__).with_suffix(".tpl")
ARMS = sealed.ARMS
CHECKS = {
    **sealed.CHECKS,
    "arrival_end": "相对 daylight 末帧新增匹配",
    "arrival_late": "相对 daylight 后四帧新增匹配",
    "partial_visibility": "疑似局部遮挡匹配",
    "pair_retention": "保留连续匹配数",
    "strict_retention": "保留严格匹配数",
}


def review(cases):
    """Apply the original one-to-one rule to all visible, partial and clipped boxes.

    These estimates, including the comparison to real-image detections, are
    deliberately separate from the detector-to-detector headline counts.
    """
    columns = ("truth", *ARMS)
    totals = {state: dict(total=0, **dict.fromkeys(columns, 0)) for state in "VPC"}
    for case in cases.values():
        if not case["review"]:
            continue
        for j, frame in enumerate(case["frames"][4:]):
            labels = [dict(track=r["code"], state=r["states"][j], box=r["boxes"][j])
                      for r in case["review"] if r["boxes"][j] is not None]
            frame["audit"] = {}
            for side in columns:
                boxes = frame["truth"] if side == "truth" else frame[side]["boxes"]
                result = probe(labels, [{"xyxy": b} for b in boxes])
                frame["audit"][side] = {code: v["iou"] for code, v in result.items()}
            for label in labels:
                if label["state"] == "U":
                    continue
                row = totals[label["state"]]
                row["total"] += 1
                for side in columns:
                    row[side] += int(label["track"] in frame["audit"][side])
    ref = read(REFERENCE/"evidence/daylight.json")["summary"]
    for state, row in totals.items():
        old = ref[state]
        require((row["total"], row["truth"], row["baseline"]) ==
                (old["count"], old["truth"], old["daylight"]), f"changed review group {state}")
    require(totals["P"]["total"] == 6 and totals["P"]["baseline"] == 1, "partial control changed")
    return totals


def confirm_pairs(cases, record, keys):
    """Check each estimate and newly matched reference, including their timing."""
    partial = record["partial_review"]
    hits = {}
    paired = {side: set() for side in ARMS}
    for key in keys:
        case = cases[key]
        for i, frame in enumerate(case["frames"], 1):
            if i > 4:
                for item in case["review"]:
                    if item["states"][i-5] == "P":
                        code = item["code"]
                        hits[key, i, code] = frame["audit"]["trial"].get(code)
            for side in ARMS:
                paired[side].update((key, i, p[0]) for p in frame[side]["pairs"])
    expected = {(o["key"], o["t_ds"], o["track"]): o["hit"] and o["hit"]["iou"]
                for o in partial["observations"]}
    require(len(hits) == len(partial["observations"]) == 6 and expected == hits
            and partial["matched"] == sum(value is not None for value in hits.values())
            and partial["source_sha256"] == sha(REFERENCE/"evidence/daylight.json"),
            "different partial matches")
    for field, a, b in (("gained", "trial", "baseline"), ("lost", "baseline", "trial")):
        require([list(t) for t in sorted(paired[a] - paired[b])] == record["vs_daylight"][field],
                f"different {field} matches")


def receipt(root, arm, folder, groups, side, totals, cases):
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
        confirm_pairs(cases, record, groups["large_right"]["keys"])
        prior = REFERENCE/"daylight/verdict.json"
        require(set(record["checks"]) == set(CHECKS) and len(CHECKS) == 27
                and record["sha256"]["daylight"] == sha(prior)
                and record["values"]["daylight"] == read(prior)["values"]["daylight"]
                and record["checks"]["partial_visibility"] == (totals["P"]["trial"] > 1),
                "changed daylight protocol or partial matches")
        require(right["time"][7]["strict"][2] == record["vs_daylight"]["end_strict"]
                and record["sha256"]["smooth"] == sha(previous.RUN/"smooth"/"verdict.json")
                and record["sha256"]["plan"] == sha(Path(__file__).with_name("PLAN.md")),
                "protocol or smooth control changed")
    return dict(path=os.path.relpath(source, folder), checks=len(record["checks"]),
                failed=[CHECKS[name] for name, passed in record["checks"].items() if not passed],
                linked=values["late_identity"]["continuous_pairs"],
                opportunities=values["late_identity"]["real_pairs"])


def template():
    """Extend the archived offline player, checking each parent hook explicitly."""
    html = sealed.LAYOUT.read_text(encoding="utf-8")
    # The replay transport, synchronisation, mask overlays and charts stay identical.
    styles, controls, script = LAYOUT.read_text(encoding="utf-8").split("<!-- slot -->")
    hooks = (
        ("</style>", styles+"</style>"),
        ('<div id="tiles">', controls+'<div id="tiles">'),
        ("setup();", script+"\nsetup();\nsetupAudit();"),
        ("frameButtons(f);", "frameButtons(f);renderAudit();"),
        ("let key='curve-07'", "let key='curve-05'"),
        ("末帧对照图", "后四帧细节图"),
        ("目视框不参与生成与自动计分，也不能验证车辆身份。",
         "目视框仅用于单列复核。它们不参与生成和自动召回统计，也不能验证车辆身份。"),
    )
    for marker, updated in hooks:
        require(html.count(marker) == 1, f"offline viewer hook changed: {marker}")
        html = html.replace(marker, updated)
    return html.replace("上轮 smooth", "上轮 daylight")


def build(arm, check=False, *, folder=None, trial_root=RUN):
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", arm) and arm not in ("stable", "smooth", "daylight"),
            "invalid candidate")
    folder = folder or RUN/arm/"viewer"
    require(folder is not None and (trial_root == RUN or RUN not in folder.parents),
            "test data cannot be exported in the study")
    require(not any(p.is_symlink() for p in (RUN, RUN/arm, folder, folder/"frames", folder/"index.html")),
            "linked output")
    real, archive = read(previous.TRUTH), previous.index(read(previous.ARCHIVE))
    models = dict(baseline=previous.evidence(REFERENCE, "daylight", real),
                  trial=previous.evidence(trial_root, arm, real))
    require(len(archive) == 47 and archive.keys() == real["windows"].keys(), "changed window set")
    if not check:
        (folder/"frames").mkdir(parents=True, exist_ok=True)

    def job(k):
        return k, sealed.compare(folder, k, archive[k], real["windows"][k], models, check)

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
            full = sealed.summary(cases, keys, side, range(8))
            require(full["hits"] == group["pooled"]["matched"] and full["extra"] == group["pooled"]["extra"]
                    and full["recall"] == group["route_mean"]["recall"]["mean"], "changed weighting")
            groups[g][side] = dict(all=full, late=sealed.summary(cases, keys, side, range(4, 8)),
                                   time=[sealed.summary(cases, keys, side, [i]) for i in range(8)])
    ref = groups["large_right"]["baseline"]
    require(ref["time"][7]["strict"] == [6, 5, 4, 3] and ref["late"]["strict"] == [26, 23, 17, 8]
            and ref["time"][7]["total"] == 14 and ref["late"]["total"] == 60, "daylight control changed")
    data = dict(cases=cases, groups=groups, arm=arm, times={s:b["time"] for s,b in models.items()},
                links={s:[os.path.relpath(p, folder) for p in b["links"]] for s,b in models.items()})
    totals = data["totals"] = review(cases)
    data["evidence"] = dict(baseline=receipt(REFERENCE, "daylight", folder, groups, "baseline", totals, cases),
                            trial=receipt(trial_root, arm, folder, groups, "trial", totals, cases))
    data["video_sha256"] = media(folder, data, check)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    layout = template()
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
