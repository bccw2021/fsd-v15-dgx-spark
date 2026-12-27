"""Read-only paired comparison after V3.official.score --full for both arms.
python3 -B -m V3.official.compare draft [--check]
Only writes compare-<arm>.json on the first run. Requires complete 47-window evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from statistics import mean

import numpy as np

from V3.evaluate import JOINT, ROOT, pixels, read, require, sha
from V3.official.score_audit import assign
from V3.viewer import digest

RUN = ROOT / "runs/v3-official-20261214"
ORIGINAL = ROOT / "runs/v3-reentry-20261214/anchor"
TRUTH = ROOT / "runs/v3-memory-20261213/vehicles/truth-boxes.json"
FIXED = {
    RUN / "anchor/score47.json": "2c93c7525191579815cf7b2d367a256f06162f5f0f239e1bfcc43b6b299eacde",
    ORIGINAL / "metrics.json": "dee28999316cbe0fe071e45fb155cbff682c45217f668e3047794592e1be15da",
    Path(__file__).with_name("score.py"): "2aeeec65d129e3f3a7275cc05974c026e7002c1edce3066d8c8169d7842eff84",
    Path(__file__).with_name("score_audit.py"): "3b613809cec7f8d1d3d3a5cd1142ada3ee78eadf96c03869ea165903bdd0fad5",
}
SCOPE = dict(all=47, curves=24, large=7, large_right=5, original=23)
QUALITY = ("lpips", "ssim", "psnr_db", "mae")
ANGLES = ("tracking_mae_deg", "observed_mae_deg", "last_gap_deg")
HIGHER = {"ssim", "psnr_db", "end_recall", "late_recall"}
ROI = {"outside_mae": ("outside", "mae"), "late_outside_mae": ("late_outside", "mae"),
       "late_gradient_mae": ("late_outside", "gradients"), "late_void_mae": ("void", "mae")}
RECALL = {"end_recall": ("end", 7), "late_recall": ("late", 4)}


def close(x, y, label):
    if x is None or y is None:
        require(x is y, f"support mismatch {label}")
    else:
        require(math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-10), f"metric drift {label}")


def avg(seq):
    values = list(seq)
    return mean(values) if values else None


def extract(w, base, raw, target, mask, reference):
    """Re-derive each window's metrics. SSIM, LPIPS, optical tracks and detections stay frozen."""
    key = w["key"]
    check_fields = ("key", "route", "cutoff", "input_sha256", "truth_sha256", "request_deg")
    require(all(w[k] == base[k] for k in check_fields) and w["anchor_stats"] == base["stats"]["anchor"],
            f"{key} mismatched anchor")
    require(len(w["images"]["frames"]) == len(w["vehicle"]) == len(w["predictions"]) == 8, key)
    err = np.abs(raw[1:].astype(np.float64) - target[1:])
    for idx, frame in enumerate(w["images"]["frames"]):
        close(frame["mae"], float(err[idx].mean()), key + " MAE")
        mse = float(np.square(err[idx]).mean())
        if mse > 0:
            close(frame["psnr_db"], 10*math.log10(255**2/mse), key + " PSNR")
        for region, field in (("outside", "metrics"), ("void", "void_metrics")):
            area = mask[region][idx]
            m = w["outside"]["frames"][idx][field]
            require(bool(area.any()) == (m is not None), "mask support")
            if m is not None:
                close(m["trial"]["mae"], float(err[idx, area].mean()), key + region)
        truth = reference["frames"][idx]
        pred = w["predictions"][idx]
        hits = assign(truth, pred)
        vehicle = w["vehicle"][idx]
        require((len(truth),len(pred),len(hits),hits) ==
                tuple(vehicle[k] for k in ("real","predicted","matched","pairs")), f"{key} vehicle pairing")

    result = {q: mean(f[q] for f in w["images"]["frames"]) for q in QUALITY}
    for q in QUALITY:
        close(result[q], w["images"]["mean"][q], key + q)
    for name,(label,metric) in ROI.items():
        start = 0 if label == "outside" else 4
        field = "void_metrics" if label == "void" else "metrics"
        col = "grad_mae" if metric == "gradients" else "mae"
        result[name] = avg(f[field]["trial"][col] for f in w["outside"]["frames"][start:] if f[field])
    for name,(_,start) in RECALL.items():
        result[name] = avg(f["matched"]/f["real"] for f in w["vehicle"][start:] if f["real"])

    angles, observed = w["flow"]["angles_deg"], base["flow"]["real"]["angles_deg"]
    if angles is None or observed is None:
        require(w["stats"] is None, "missing angles")
        result.update(dict.fromkeys(ANGLES))
    else:
        require(len(angles) == len(observed) == len(w["request_deg"]) == 8, "invalid angle length")
        gap = [abs(a-b) for a,b in zip(angles,w["request_deg"])]
        result.update(tracking_mae_deg=mean(gap), last_gap_deg=gap[-1],
                      observed_mae_deg=mean(abs(a-b) for a,b in zip(angles,observed)))
        for name in ANGLES:
            close(result[name], w["stats"][name], key + name)
    return result


def scores(arm):
    path = RUN / arm / "score47.json"
    pack = read(path)
    require(pack["arm"] == arm and len(pack["windows"]) == len(set(pack["keys"])) == 47,
            "wrong score scope")
    require([w["key"] for w in pack["windows"]] == pack["keys"], "duplicate, missing or reordered window")
    require(all(sha(ROOT / src) == h for src,h in pack["sources"].items()), "score dependency changed")
    return pack


def extract_all(arm, reports):
    base = read(ORIGINAL / "metrics.json")
    truth = read(TRUTH)["windows"]
    generation = read(RUN / f"{arm}-47.json")
    require(generation["arm"] == arm and set(generation["records"]) == set(base["keys"]), "generation manifest")
    require(reports["trial"]["keys"] == reports["anchor"]["keys"] == base["keys"], "window pairing")
    require(all(reports["trial"][k] == reports["anchor"][k] for k in ("environment", "lpips", "detector", "protocol")),
            "different metric settings")
    for name, digest_value in generation["code"].items():
        require(sha(Path(__file__).parent / name)==digest_value, "generation code changed " + name)
    packets = []
    for i, ref in enumerate(base["windows"]):
        key = ref["key"]
        target = pixels(JOINT / "truth" / (key + ".npy"))
        require(digest(target) == ref["truth_sha256"] == truth[key]["digest"] and
                digest(target[0]) == ref["input_sha256"] and truth[key]["route"] == ref["route"], key)
        p = ORIGINAL / key
        mask_sha = sha(p / "masks.npz")
        require(mask_sha == base["files_sha256"][key]["masks.npz"], "mask changed " + key)
        with np.load(p / "masks.npz", allow_pickle=False) as f:
            mask = {k: f[k] for k in ("outside", "void")}
        packet = dict(key=key, route=ref["route"], cutoff=ref["cutoff"])
        for name, folder in (("anchor",p),("trial",RUN/arm/key)):
            w = reports[name]["windows"][i]
            raw = pixels(folder / "rgb.npy")
            path = folder / "result.json"
            metadata = read(path)
            require(sha(path) == w["result_sha256"] and metadata["seconds"] == w["seconds"] and
                    w["mask_sha256"] == mask_sha and digest(raw) == metadata["rgb_sha256"] == w["rgb_sha256"],
                    "unpaired file " + key)
            if name == "anchor":
                require(ref["rgb_sha256"] == w["rgb_sha256"], "anchor changed " + key)
                control = metadata
                packet["anchor_steps"]=metadata["trace"]["method"]["steps"]
            else:
                require(generation["records"][key] == w["result_sha256"] and
                        metadata["noncausal"] == reports[name]["noncausal"] and
                        metadata["target_c2w_m"] == control["trace"]["target_c2w_m"] and
                        metadata["seed"] == control["seed"] == 17, "changed target " + key)
                if "frozen_sha" in metadata:
                    source_file=RUN/"frozen"/arm/key/"result.json"
                    require(metadata["frozen_sha"]==sha(source_file), "invalid transfer result")
                    frozen=read(source_file)
                    require(all(frozen["trace"][k]==control["trace"][k] for k in
                            ("target_c2w_m","camera_hashes","clip_sha256","noise_sha256","source_sha256","prior_latent_sha"))
                            and frozen["rgb_sha256"]==w["rgb_sha256"], "transfer changed control " + key)
                    packet["trial_steps"]=frozen["trace"]["method"]["steps"]
                else:
                    packet["trial_steps"]=metadata["steps"]
                if arm == "draft":
                    trace=control["trace"]
                    require(metadata["hashes"]["latents"]==trace["noise_sha256"] and
                            metadata["hashes"]["clip_feature"]==trace["clip_sha256"] and
                            metadata["hashes"]["control_camera_latents_input"]==
                            trace["camera_hashes"]["control_camera_latents_input"],"draft conditions changed")
                    require(digest(pixels(p/"draft.npy")) == control["draft_sha256"] ==
                            metadata["source_rgb_sha256"] and metadata["steps"] == 4 and
                            metadata["source_c2w_m"] == metadata["target_c2w_m"], "draft input drift " + key)
                packet["same_rgb"] = control["rgb_sha256"] == w["rgb_sha256"]
            packet[name] = extract(w, ref, raw, target, mask, truth[key])
        packets.append(packet)
    return packets


def counts(items, sign):
    d = [row["delta"]*sign for row in items]
    return dict(improved=sum(x > 0 for x in d),worse=sum(x < 0 for x in d),same=sum(x == 0 for x in d))


def difference(anchor, trial):
    return dict(anchor=anchor,trial=trial,delta=trial-anchor if anchor is not None and trial is not None else None)


def pair(rows, metric):
    sign = 1 if metric in HIGHER else -1
    valid = [dict(key=w["key"],route=w["route"],**difference(w["anchor"][metric],w["trial"][metric]))
             for w in rows if w["anchor"][metric] is not None and w["trial"][metric] is not None]
    routes = defaultdict(list)
    for w in valid:
        routes[w["route"]].append(w)
    by_route = {}
    for route,values in sorted(routes.items()):
        delta = difference(*(mean(w[k] for w in values) for k in ("anchor","trial")))
        by_route[route] = dict(keys=[w["key"] for w in values], **delta)
    overall = difference(*(avg(w[k] for w in by_route.values()) for k in ("anchor","trial")))
    changes = [w for w in valid if w["delta"]*sign < 0]
    return dict(**overall,better="higher" if sign>0 else "lower",
                valid_windows=len(valid),valid_routes=len(routes),
                omitted=[w["key"] for w in rows if w["anchor"][metric] is None or w["trial"][metric] is None],
                windows=counts(valid,sign),routes=counts(by_route.values(),sign),by_route=by_route,
                worst_value=min(valid,key=lambda w:w["trial"]*sign,default=None),
                worst_change=min(changes,key=lambda w:w["delta"]*sign,default=None))


def group(name, reports, samples, arms):
    keys = reports["anchor"]["keys"]
    require(keys == reports["trial"]["keys"] and len(keys) == SCOPE[name], "changed cohort " + name)
    rows = [w for w in samples if w["key"] in keys]
    out = dict(windows=len(rows), routes=len({w["route"] for w in rows}),
               identical_rgb=sum(w["same_rgb"] for w in rows), by_metric={})
    if "anchor_steps" in rows[0]:
        out["step_pairs"]=dict(Counter(f"{r['anchor_steps']} vs {r['trial_steps']}" for r in rows))
    for metric in rows[0]["anchor"]:
        d = pair(rows,metric)
        out["by_metric"][metric] = d
        for side,g in reports.items():
            if metric in ANGLES:
                common = reports["trial"]["angle"]["common"]
                value = common["route_mean"][side][metric] if common["valid_windows"] else None
                require(d["valid_windows"] == common["valid_windows"] and d["valid_routes"] == common["valid_routes"],
                        "angle support " + name)
            elif metric in ROI:
                a,b = ROI[metric]
                value = g[a][b]
            elif metric in RECALL:
                value = g[RECALL[metric][0]]["route_mean"]
            else:
                value = g["images"][metric]
            close(d[side],value, metric + "/" + name)
    out["angle_coverage"] = dict(
        common=[w["key"] for w in rows if all(w[s]["tracking_mae_deg"] is not None for s in reports)],
        failed={s:[w["key"] for w in rows if w[s]["tracking_mae_deg"] is None] for s in reports},
        lost=[w["key"] for w in rows if w["anchor"]["tracking_mae_deg"] is not None and w["trial"]["tracking_mae_deg"] is None],
        recovered=[w["key"] for w in rows if w["anchor"]["tracking_mae_deg"] is None and w["trial"]["tracking_mae_deg"] is not None])
    out["latency_s"] = {s:g["latency_s"] for s,g in reports.items()}
    out["vehicles"] = {}
    for side,g in reports.items():
        out["vehicles"][side] = {}
        chosen = [w for w in arms[side]["windows"] if w["key"] in keys]
        for period,start in (("all_frames",0),("late",4),("end",7)):
            frames = [f for w in chosen for f in w["vehicle"][start:]]
            rec = {k:sum(f[k] for f in frames) for k in ("matched","predicted","real")}
            rec["strict"] = sum(p["overlap"]>=.60 for f in frames for p in f["pairs"])
            require(all(rec[k]==g[period][k] for k in rec), "inconsistent overlap threshold")
            out["vehicles"][side][period]=rec
    return out


def compare(arm):
    require(re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]*", arm) and arm!="anchor","expected a trial arm")
    for path,h in FIXED.items():
        require(sha(path)==h,"changed CPU reference " + str(path))
    reports = dict(anchor=scores("anchor"),trial=scores(arm))
    previews = []
    for side,name in (("anchor","anchor"),("trial",arm)):
        preview = RUN/name/"score7.json"
        if preview.exists():
            previews.append(preview)
            sealed=read(preview)
            subset={w["key"]:w for w in reports[side]["windows"] if w["key"] in sealed["keys"]}
            require(len(subset)==len(sealed["windows"])==7 and
                    all(subset[w["key"]]==w for w in sealed["windows"]), "preview drift " + name)
    data = extract_all(arm,reports)
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in (*FIXED, *previews, Path(__file__).resolve(), RUN/arm/"score47.json")}
    return dict(trial=arm,anchor="anchor",sources=hashes,
                timing_scope={s:d["timing_scope"] for s,d in reports.items()},
                noncausal=reports["trial"]["noncausal"],
                rules="Delta = trial minus anchor. Direction applies to both window and trip counts. "
                "Use equal valid frames per window, equal windows per trip and equal trips. "
                "Angles only on jointly valid tracks. Image metrics keep all paired windows. "
                "Frame recall omits frames without real detections. Aggregate vehicle counts use all frames. "
                "Recomputed raw MAE, PSNR, fixed-mask MAE and one-to-one IoU assignment. "
                "Retained original SSIM, LPIPS, gradient measurements, detector boxes and optical tracks. "
                "Seconds denote window latency, not necessarily the same pipeline. No pass/fail decision.",
                groups={g:group(g,{s:d["groups"][g] for s,d in reports.items()},data,reports) for g in SCOPE},
                windows=data)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm")
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = compare(args.arm)
    path = RUN / f"compare-{args.arm}.json"
    data = json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    if args.check or path.exists():
        require(path.read_text()==data,"changed paired comparison")
    else:
        with path.open("x") as f:f.write(data)
    for name,grp in result["groups"].items():
        print(args.arm,name,"angle windows",len(grp["angle_coverage"]["common"]),"of",grp["windows"])
        for metric in ("lpips","ssim","psnr_db","late_outside_mae","tracking_mae_deg"):
            d=grp["by_metric"][metric]
            print(metric,d["anchor"],d["trial"],d["routes"],"worst",d["worst_change"] and d["worst_change"]["key"])


if __name__=="__main__":main()
