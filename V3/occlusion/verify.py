"""Read-only audit of paired RGB, timestamps, motion and detections. python3 -B -m V3.occlusion.verify ARM [--partial]."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from . import score as s
from V3.continuity import verify as continuity
from V3.visibility import verify as old
from V3.evaluate import ROOT, read, require, sha
from V3.late.verify import paired_window, timing, verify_metrics, verify_cars
from V3.late import verify as prior


def verify(arm, partial=False):
    require(sha(Path(prior.__file__)) == "b62474b03616c6fa6956e962a156e65dc5f422f8b5d7df899b12f70f0f552dc6",
            "changed verification protocol")
    root = s.arm_path(arm)
    dest, det, scores = s.paths(arm, partial)
    data, boxes, report = (read(p) for p in (dest, det, scores))
    truth = read(s.vis.VEHICLES / "truth-boxes.json")
    require(data["arm"] == boxes["side"] == report["arm"] == arm and data["eligible"] == (not partial)
            and all(p["partial"] == partial for p in (data, boxes, report)), "unexpected replay state")
    require(report["pred_boxes_sha"] == sha(det) and report["reference_boxes_sha"] ==
            sha(s.vis.VEHICLES / "truth-boxes.json") and report["model"] == boxes["model"]
            == dict(truth["model"], threads=2), "unpaired detection sources")
    ref = s.stable()
    files, manifest = s.scope(root, partial, ref)
    require(data["files_sha256"] == files and data["inference"] == manifest, "changed manifest or predictions")
    prev = s.old.archive(files)
    refs, sealed = s.controls(prev, ref)
    rows, vehicles = ({w["key"]: w for w in p["windows"]} for p in (data, report))
    expected = ref["active"] if partial else ref["keys"]
    require(data["driver_matches_V3"] == data["n_windows"] == len(data["windows"]) == len(report["windows"])
            == len(rows) == len(files) and list(rows) == data["keys"] == expected
            and rows.keys() == vehicles.keys() == boxes["windows"].keys() <= truth["windows"].keys()
            and data["n_routes"] == len({w["route"] for w in rows.values()})
            and data["future_frames"] == len(rows) * 8, "unpaired replay scope")
    for group, count in (("original", 23), ("curves", 24), ("right", 12), ("large_right", 5)):
        expected = [key for key in ref["groups"][group]["keys"] if key in rows]
        require(expected == data["groups"][group]["keys"] == report["groups"][group]["keys"]
                and (partial or len(expected) == count), f"{group} scope")
    require(data["groups"]["large"]["keys"] == ref["active"], "changed seven-window group")
    for key, row in rows.items():
        seconds = paired_window(root, row, ref, refs, manifest, sealed)
        drivers = [read(folder / key / "driver.json") for folder in (root, s.STABLE)]
        # An encoder call counter can be local to the launch process.
        for driver in drivers:
            driver.pop("at", None)
            driver["shared"].pop("call", None)
        require(drivers[0] == drivers[1], f"{key} inconsistent frozen driving result")
        old.verify_window(root, row, truth["windows"][key], boxes["windows"][key], vehicles[key])
        require(all(row["stages_s"][arm][k] == v for k, v in seconds.items())
                and vehicles[key]["route"] == row["route"] and vehicles[key]["angle"] == row["request_deg"][-1],
                f"{key} unpaired timing or vehicle group")
    source = data["source_sha256"]
    require(all(source[k] == v for k, v in sealed.items()) and
            all(sha(ROOT / k) == v for k, v in source.items()), "changed sources")
    verify_metrics(data, list(rows.values()), refs)
    hard = verify_cars(report, boxes, list(rows.values()))
    print(arm, "verified", len(rows), "windows", len(rows)*8, "frames", data["n_routes"], "routes",
          dict(Counter(w["method"]["steps"] for w in rows.values())), "curve-01 IoU", hard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--check", action="store_true", help="Verification is always read-only")
    args = parser.parse_args()
    verify(args.arm, args.partial)
