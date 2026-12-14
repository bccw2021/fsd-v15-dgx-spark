"""Offline CPU audit after scoring. Use python3 -B -m V3.occlusion.identity ARM [--partial] [--check]."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import re

import numpy as np
import PIL

from V3.continuity import identity_eval as original
from V3.evaluate import JOINT, ROOT, pixels, read, require, sha
from V3.viewer import digest, png

from V3.late import identity as prior
from V3.late.identity import (RULES, assignments, diagnose, offset, detection,
                              late_paths, measure, summary, check_ids)

RUN = ROOT / "runs/v3-occlusion-20261214"
OUT = RUN / "identity"
OLD = original.RUN
FROZEN = {
    **prior.FROZEN,
    Path(prior.__file__).resolve(): "ba0e1ffd7b2072767e50aa8ce8de3e524b7e132fd5de8e0863e2d86920eee206",
}


def audit(arm, partial=False):
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", arm), "invalid arm")
    root = OLD if arm == "stable" else RUN
    prefix = arm + ("-partial" if partial else "")
    boxes_path = root / f"vehicles/{prefix}-boxes.json"
    score_path = root / f"vehicles/{prefix}-scores.json"
    metrics_path = root / arm / ("partial.json" if partial else "metrics.json")
    for path, expected in FROZEN.items():
        require(sha(path) == expected, f"changed reference {path}")
    require(original.PROTOCOL == read(OLD / "identity/protocol.json"), "changed original protocol")
    stable, history = read(OLD / "stable/metrics.json"), read(OLD / "ids/manifest.json")
    prev = read(OLD / "vehicles/stable-boxes.json")
    archived = read(OLD / "identity/stable.json")
    real, pred, scores, metrics = read(original.TRUTH), read(boxes_path), read(score_path), read(metrics_path)
    require(scores["arm"] == metrics["arm"] == pred["side"] == arm and scores["partial"] is partial
            and metrics["partial"] is partial and scores["model"] == pred["model"] == prev["model"]
            and scores["pred_boxes_sha"] == sha(boxes_path)
            and scores["reference_boxes_sha"] == FROZEN[original.TRUTH], "unpaired detections")
    for path in (boxes_path, score_path):
        require(metrics["source_sha256"][str(path.relative_to(ROOT))] == sha(path), f"stale {path}")
    scope = set(stable["active"] if partial else stable["keys"])
    scored = {w["key"]: w for w in scores["windows"]}
    cases = {w["key"]: w for w in metrics["windows"]}
    require(len(scope) == (7 if partial else 47) and scope == cases.keys() == scored.keys() == pred["windows"].keys()
            and len(metrics["windows"]) == len(scores["windows"]) == len(scope), "incomplete cohort")
    rows, reviewed, crops = [], [], {}
    for w in stable["windows"]:
        key = w["key"]
        if key not in scope:
            continue
        trial, official = cases[key], scored[key]
        folder = root / arm / key
        meta = read(folder / "result.json")
        a, b = real["windows"][key], pred["windows"][key]
        require(all(w[k] == trial[k] for k in ("route", "cutoff", "input_sha256", "request_deg",
                                               "method", "truth_sha256", "gate_applied"))
                and meta["key"] == key and meta["history"][-1] == w["cutoff"] and meta["seed"] == 17
                and meta["trace"]["variant"] == arm and meta["input_sha256"] == w["input_sha256"]
                and a["route"] == b["route"] == w["route"] == official["route"] == meta["route"]
                and len(official["frames"]) == 8, f"{key} unpaired replay")
        clip = pixels(folder / "rgb.npy")
        truth = pixels(JOINT / "truth" / f"{key}.npy")
        require(digest(clip) == b["digest"] == meta["rgb_sha256"] == trial["rgb_sha256"]
                and digest(truth) == a["digest"] == w["truth_sha256"]
                and digest(truth[0]) == w["input_sha256"], f"{key} unpaired RGB")
        generated, baseline = original.boxes(b), original.boxes(prev["windows"][key])
        row = measure(w, original.boxes(a), generated, baseline, official["frames"])
        row["input_ids"] = check_ids(meta, w, history)
        rows.append(row)
        refs, paths = original.review_paths(key)
        if paths:
            reviewed.append(measure(w, refs, generated, baseline, paths=paths))
            crops[key] = truth, clip
    if arm == "stable":
        for actual, reference in ((rows, archived["windows"]), (reviewed, archived["review"]["windows"])):
            for item, old in zip(actual, (r for r in reference if r["key"] in scope), strict=True):
                require(all(item[k] == old[k] for k in ("key", "route", "counts", "tracks"))
                        and json.loads(json.dumps(item["generated_links"])) == old["generated_links"],
                        f"{item['key']} changed reference associations")
    groups = {}
    for name, cohort in read(OLD / "vehicles/stable-scores.json")["groups"].items():
        keys = scope.intersection(cohort["keys"])
        require(keys == set(scores["groups"][name]["keys"]), f"changed {name} group")
        if keys:
            groups[name] = summary([w for w in rows if w["key"] in keys])
    right = set(scores["groups"]["large_right"]["keys"])
    review = dict(summary=summary(reviewed, True), large_right=summary([w for w in reviewed if w["key"] in right], True),
                  windows=reviewed)
    require(len(right) == 5 and groups["large_right"]["pooled"]["real_pairs"] == 81
            and review["summary"]["pooled"]["real_pairs"] == 42
            and review["large_right"]["pooled"]["real_pairs"] == 28, "changed fixed associations")
    paths = [*FROZEN, boxes_path, score_path, metrics_path, Path(__file__).resolve()]
    report = dict(arm=arm, partial=partial, protocol=RULES, groups=groups, windows=rows, review=review,
                  command=f"python3 -B -m V3.occlusion.identity {arm}" + (" --partial" if partial else ""),
                  sha256={str(p.relative_to(ROOT)): sha(p) for p in paths},
                  environment=dict(device="CPU", python=platform.python_version(), numpy=np.__version__,
                                   pillow=PIL.__version__))
    return report, crops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report, crops = audit(args.arm, args.partial)
    if not args.check:
        OUT.mkdir(parents=True, exist_ok=True)
    prefix = args.arm + ("-partial" if args.partial else "")
    original.write(OUT / f"{prefix}.json", report, args.check)
    png(OUT / f"{prefix}.png", original.sheet(report, crops), args.check)
    for name, g in (("large_right", report["groups"]["large_right"]), ("reviewed", report["review"]["large_right"])):
        late, end = g["late"]["pooled"], g["end"]
        print(prefix, name, "late pairs", late["continuous_pairs"], "/", late["real_pairs"],
              "late hits", late["matched_boxes"], "/", late["real_boxes"],
              "end", end["matched"], "/", end["real"], "loss", g["pooled"]["end_loss"], "/", g["pooled"]["end_eligible"])


if __name__ == "__main__":
    main()
