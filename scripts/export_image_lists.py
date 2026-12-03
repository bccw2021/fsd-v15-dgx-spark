"""List exact nuScenes JPEG paths for a first usable training and evaluation window."""
import argparse
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def write_lists(directory):
    original = json.loads((directory / "first_window.json").read_text())
    selected = {}
    for w in rows(directory / "windows.jsonl.gz"):
        split = w["split"]
        if split in selected or not w["causal_images"]:
            continue
        if split == "train" and w["scene_token"] != original["scene_token"]:
            continue
        selected[split] = w
        if len(selected) == 2:
            break
    if set(selected) != {"train", "val"}:
        raise ValueError("No eligible pilot window for both splits")
    wanted = {key for w in selected.values() for key in w["history"]}
    frames = {f["token"]: f for f in rows(directory / "frames.jsonl.gz") if f["token"] in wanted}
    report = {}
    for split, w in selected.items():
        history = [frames[key] for key in w["history"]]
        paths = [camera["path"] for f in history for camera in f["cameras"].values()]
        missing = [p for p in paths if not (ROOT / "samples" / "surround" / Path(p).name).is_file()]
        assert len(set(paths)) == 24
        name = f"first_causal_{split}_missing_images.txt"
        (directory / name).write_text("\n".join(missing) + "\n")
        report[split] = {"scene_token": w["scene_token"], "token": w["token"],
                         "history_frame_idx": [f["frame_idx"] for f in history],
                         "max_exposure_minus_reference_us": max(
                             c["timestamp_us"] - f["timestamp_us"] for f in history for c in f["cameras"].values()),
                         "image_count": len(paths), "missing_from_bundle": len(missing), "missing_list": name}
    (directory / "pilot_windows.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, default=ROOT / "data")
    write_lists(cli.parse_args().manifest)
