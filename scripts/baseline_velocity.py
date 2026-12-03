"""Score the last measured planar velocity on real indexed nuScenes windows."""
import argparse
import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def evaluate(path, split, causal_only):
    total_ade = total_fde = 0.0
    n = 0
    scenes = set()
    with gzip.open(path, "rt") as f:
        for line in f:
            w = json.loads(line)
            if w["split"] != split or (causal_only and not w["causal_images"]):
                continue
            vx, vy = w["cv_velocity_xy_mps"]
            distances = [math.hypot(vx * dt - x, vy * dt - y)
                         for dt, (x, y) in zip(w["future_dt_s"], w["future_xy_m"], strict=True)]
            if len(distances) != 8 or not all(map(math.isfinite, distances)):
                raise ValueError(f"Bad trajectory for {w['token']}")
            total_ade += sum(distances) / len(distances)
            total_fde += distances[-1]
            n += 1
            scenes.add(w["scene_token"])
    if n == 0:
        raise ValueError("No matching windows")
    return {"split": split, "causal_history_images_only": causal_only, "scenes": len(scenes),
            "windows": n, "ADE_m": total_ade / n, "FDE_m": total_fde / n}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, default=ROOT / "data", help="Directory with windows.jsonl.gz")
    cli.add_argument("--split", choices=["train", "val"], default="val")
    cli.add_argument("--causal-only", action="store_true", help="Require on-time exposure for all 24 input images")
    args = cli.parse_args()
    print(json.dumps(evaluate(args.manifest / "windows.jsonl.gz", args.split, args.causal_only), indent=2))


if __name__ == "__main__":
    main()
