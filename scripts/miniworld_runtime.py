"""Pinned MiniWorld loading and explicit single-camera conditioning contracts."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source/MiniWorld"
PIN = "e484206bbd4360ae56ed8abad51c83f2457ac092"
BASE = ROOT / "weights/miniworld/MiniWorld_0_5b_re10k.pt"
VAE = ROOT / "weights/miniworld/Wan2.2_VAE.pth"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def setup():
    revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise RuntimeError(f"Expected MiniWorld {PIN}; found {revision}")
    sys.path.insert(0, str(SOURCE))
    torch.set_num_threads(4)


def environment():
    versions = {}
    for name in ("torch", "torchvision", "numpy", "einops", "flash-attn", "av", "pillow", "timm"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "machine": platform.machine(),
            "device": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
            "versions": versions, "miniworld_revision": PIN,
            "command": " ".join(sys.argv)}


def load_model(frames=3, height=256, width=448, checkpointing=True):
    from miniworld.denoiser import Denoiser, DenoiserConfig
    raw = torch.load(BASE, map_location="cpu", weights_only=True)
    weights = raw if "net.x_embedder.proj.weight" in raw else raw.get("ema_model", raw.get("model"))
    meta = raw.get("meta", {})
    if weights is None:
        raise ValueError("Missing MiniWorld state dict")
    config = dict(wm_model="0.5B", latent_size=(height // 16, width // 16),
                  latent_channels=48, latent_frames=frames, cond_dim=720,
                  cond_per_token=True, wm_use_checkpoint=checkpointing,
                  adaln_mode="adaln_lora", cond_dropout_prob=0.0,
                  df_chunk_size=2, timestep_shift=float(meta.get("timestep_shift", 2.667)))
    model = Denoiser(DenoiserConfig(**config))
    # Only analytic position tables depend on our smaller temporal window and
    # wider grid. Every learned tensor must still match the released checkpoint.
    position_keys = {"net.feat_rope.freqs_cos", "net.feat_rope.freqs_sin"}
    original_positions = {key: list(weights[key].shape) for key in position_keys}
    filtered = {key: value for key, value in weights.items() if key not in position_keys}
    mismatch = model.load_state_dict(filtered, strict=False)
    if set(mismatch.missing_keys) != position_keys or mismatch.unexpected_keys:
        raise RuntimeError(f"Unexpected pretrained weight mismatch: {mismatch}")
    model.to("cuda").eval()
    return model, {"config": config, "upstream_metadata": meta,
                   "timestep_shift_source": "metadata or explicit 2.667 from upstream 240x320 recipe; bare artifact has no training metadata",
                   "regenerated_analytic_position_tables": original_positions,
                   "learned_weights_strictly_matched": True}


def static_rays(intrinsic, frames, height, width, device="cuda"):
    from miniworld.conditioning.actions import ConditioningConfig, build_cond_seq_for_batch
    k = torch.as_tensor(intrinsic, dtype=torch.float32, device=device)
    pose = torch.cat([torch.stack([k[0, 0] / width, k[1, 1] / height,
                                  k[0, 2] / width, k[1, 2] / height]),
                      torch.eye(3, 4, device=device).flatten()])
    poses = pose[None, None].repeat(1, (frames - 1) * 4 + 1, 1)
    # Constant identity is a camera-attached query convention. It does not
    # assert that the car is stationary and does not supply future ego poses.
    return build_cond_seq_for_batch(cfg=ConditioningConfig(use_pose_cond=True),
                                   poses=poses, actions=None, t_latent=frames,
                                   h_lat=height // 16, w_lat=width // 16)


def condition_for(sample, include_uve=True):
    from miniworld_conditioned import pack_spatial_condition
    latents = sample["target_latents"]
    frames, h, w = latents.shape[2:]
    rays = static_rays(sample["intrinsic"], frames, h * 16, w * 16)
    if not include_uve:
        return rays
    # The last causal stream feature already contains the observed history.
    # Repetition is a baseline: no future feature or future pose is inserted.
    feature = sample["uve_features"][-1:].to("cuda").float()[None].expand(1, frames, -1, -1, -1)
    valid = torch.ones(1, frames, 1, *feature.shape[-2:], device="cuda")
    return pack_spatial_condition(rays, feature, valid)


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
