"""Verify the six bundled nuScenes JPEGs, their exposure/poses and one offline forward pass."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_trajectory import CAMERAS, ROOT, DepthBEVNetwork, read_camera, records


@torch.inference_mode()
def check(device):
    token = json.loads((ROOT / "data/first_window.json").read_text())["history"][0]
    frame = next(row for row in records(ROOT / "data/frames.jsonl.gz") if row["token"] == token)
    if frame["frame_idx"] != 0 or set(frame["cameras"]) != set(CAMERAS):
        raise ValueError("Expected the first frame of the indexed six-camera sample")
    folder = ROOT / "samples/surround"
    supplied = {p.name for p in folder.glob("*.jpg")}
    expected = {Path(c["path"]).name for c in frame["cameras"].values()}
    if len(expected) != 6 or supplied != expected:
        raise ValueError(f"Supplied JPEG names differ from index: {sorted(supplied ^ expected)}")
    inputs, offsets = [], {}
    for name in CAMERAS:
        camera = frame["cameras"][name]
        relative = Path(camera["path"])
        stamp = camera["timestamp_us"]
        if relative.parent != Path("samples") / name or not relative.name.endswith(f"__{name}__{stamp}.jpg"):
            raise ValueError(f"{name} image path does not match camera or exposure timestamp")
        offsets[name] = stamp - frame["timestamp_us"]
        if offsets[name] > 0:
            raise ValueError(f"{name} was exposed after the reference time")
        image, k, ext = read_camera(folder / relative.name, camera, 256, 448)
        ext = np.asarray(ext)
        rotation = ext[:3, :3]
        if (not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or
                not np.allclose(k[2], [0, 0, 1]) or not np.isfinite(ext).all() or
                not np.allclose(ext[3], [0, 0, 0, 1]) or
                not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or
                not np.isclose(np.linalg.det(rotation), 1., atol=1e-5)):
            raise ValueError(f"Invalid pinhole intrinsics or rigid transform for {name}")
        inputs.append((image, k, ext))
    rgb, k, ext = [torch.tensor(np.stack(group), dtype=torch.float32, device=device)[None, None]
                   for group in zip(*inputs)]
    torch.manual_seed(17)
    model = DepthBEVNetwork(apple_encoder=True).to(device).eval()
    warp = torch.eye(3, device=device)[None, None]
    # At the first pose there is no past speed estimate. Never infer it from the next pose.
    condition = torch.tensor([0., 0., 0., 1., 0.], device=device)[None, None]
    out = model(rgb / 255., k, ext, warp, condition)
    if out["paths_m"].shape != (1, 1, 3, 8, 2) or not all(x.isfinite().all() for x in out.values()):
        raise ValueError("Unexpected trajectory shape or nonfinite model output")
    return {"device": str(device), "sample": token, "input_times": 1,
            "exposure_minus_reference_us": offsets, "finite": True,
            "shape": {key: list(t.shape) for key, t in out.items()},
            "status": "Single-frame geometry and forward pass verified. Trajectory accuracy unmeasured."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(json.dumps(check(torch.device(args.device)), indent=2))
