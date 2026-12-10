"""CPU-only scoring of the added cache+velocity arm against the sealed original clip.

Same measurement code, same frame ordering and same per-frame weighting as
``quality.py``; the sealed ``quality.json`` is only read, never rewritten.
"""
from pathlib import Path
import argparse
import json

import numpy as np

from .fine_ablation import ARM, CASES
from .inputs import RUN as SEALED
from .quality import FILES, METHOD, cv2, measure, sha, summarize, validate


def load(folder):
    return [np.load(folder / name, mmap_mode="r", allow_pickle=False) for name in FILES]


def one_case(name, root):
    original = SEALED / name / "original"
    added = root / name / ARM
    ref_rgb, ref_poses, ref_K = load(original)
    rgb, poses, K = load(added)
    validate(rgb, poses, K)
    if rgb.shape != ref_rgb.shape or not np.array_equal(K, ref_K) or not np.array_equal(poses, ref_poses):
        raise ValueError(f"Unmatched pose, resolution or focal length in {added}")
    ref_record, baseline = measure(ref_rgb, ref_poses, ref_K, None, store=True)
    record, _ = measure(rgb, poses, K, baseline)
    out = dict(
        case=name,
        original=ref_record["summary"],
        cache_velocity=record["summary"],
        valid=record["valid"],
        sha256={label: {p: sha(folder / p) for p in FILES}
                for label, folder in (("original", original), (ARM, added))},
    )
    out["gates"] = gates(out["original"], out["cache_velocity"])
    print(name, "warp", round(record["summary"]["common_warp_mae"], 3),
          "baseline", round(record["summary"]["baseline_common_warp_mae"], 3),
          "coverage", round(record["summary"]["coverage"], 4), flush=True)
    return out


def gates(original, added):
    """The acceptance rules fixed in PLAN.md, applied unchanged."""
    def finite(value):
        return value is not None and np.isfinite(value)

    checks = {
        "warp": finite(added["common_warp_mae"]) and finite(added["baseline_common_warp_mae"])
        and added["common_warp_mae"] <= added["baseline_common_warp_mae"],
        "new": finite(added["common_new_warp_mae"]) and finite(added["baseline_common_new_warp_mae"])
        and added["common_new_warp_mae"] <= added["baseline_common_new_warp_mae"],
        "motion": finite(added["motion_px"]) and finite(original["motion_px"])
        and original["motion_px"] > 0 and added["motion_px"] >= 0.9 * original["motion_px"],
        "coverage": finite(added["coverage"]) and added["coverage"] >= original["coverage"] - 0.02,
        "geometry": finite(added["lk_rotation_px"]) and finite(original["lk_rotation_px"])
        and added["lk_rotation_px"] <= original["lk_rotation_px"],
        "edge": finite(added["edge_warp_mae"]) and finite(original["edge_warp_mae"])
        and added["edge_warp_mae"] <= original["edge_warp_mae"],
    }
    return dict(checks=checks, passed=all(checks.values()))


def average(cases, key):
    values = [c[key] for c in cases]
    return float(np.mean(values)) if all(v is not None for v in values) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    cases = []
    for name in CASES:
        if (SEALED / name / "original" / "rgb.npy").is_file() and (root / name / ARM / "rgb.npy").is_file():
            cases.append(one_case(name, root))
    if not cases:
        raise SystemExit("No complete pair found.")
    summary = {
        "original": {k: average([c["original"] for c in cases], k)
                     for k in ("common_warp_mae", "common_new_warp_mae", "coverage",
                               "motion_px", "edge_warp_mae", "grid", "lk_rotation_px")},
        ARM: {k: average([c[ARM] for c in cases], k)
              for k in ("common_warp_mae", "common_new_warp_mae", "coverage",
                        "motion_px", "edge_warp_mae", "grid", "lk_rotation_px")},
        "original_reference": {k: average([c["original"] for c in cases], k)
                               for k in ("baseline_common_warp_mae", "baseline_common_new_warp_mae")},
    }
    output = dict(
        method=METHOD,
        source=sha(__file__),
        cv2=cv2.__version__,
        numpy=np.__version__,
        arm=ARM,
        note="Four cases, equal weight per case. The original clip is the sealed artifact of "
             "runs/v2-atlas-views-20261209; only this arm was generated here.",
        cases={c["case"]: c for c in cases},
        summary=summary,
        cases_passed=sum(c["gates"]["passed"] for c in cases),
        cases_total=len(cases),
    )
    target = root / "fine-quality.json"
    temp = target.with_suffix(f".{__import__('os').getpid()}.tmp")
    temp.write_text(json.dumps(output, allow_nan=False, ensure_ascii=False, indent=2) + "\n")
    temp.replace(target)
    print("saved", target, len(cases), "cases", output["cases_passed"], "passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
