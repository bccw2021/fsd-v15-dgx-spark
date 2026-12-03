"""Connect a frozen, locally cached Meta DINOv3 ViT-L/16 to uve_reference.py.

Run `python uve_dinov3_demo.py` in this workspace to try six
near-synchronous real camera images bundled with the PETR example. Alternatively,
use --view front_0.jpg front_1.jpg --view left_0.jpg left_1.jpg (repeat for
additional views, always in the same order, front first). Supply the same
timestamps in each list; the program does not synchronize or rectify the views.
--save-patches stores frozen backbone output for training your own fusion module.
Weights are loaded from a local directory or an already authorized HF cache.
The fusion module and both task readouts start with random weights.
"""

import argparse
import math
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, AutoModel

from uve_reference import OfflineHeads, SharedVisualEncoder


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = str(ROOT / "weights" / "dinov3-vitl16")
SAMPLE_DIR = ROOT / "samples" / "surround"
SAMPLE_CAMERAS = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "BACK", "BACK_LEFT", "BACK_RIGHT")


def sample_views():
    views = []
    for name in SAMPLE_CAMERAS:
        files = sorted(SAMPLE_DIR.glob(f"*__CAM_{name}__*.jpg"))
        if len(files) != 1:
            raise ValueError(f"Expected one bundled CAM_{name} image; use --view for your own clip")
        views.append(files)
    return views


@torch.no_grad()
def extract_patches(views, processor, backbone):
    """One regular, pre-aligned clip. Output axes: batch, time, view, grid Y, grid X, channel."""
    times = len(views[0])
    if not times or any(len(view) != times for view in views):
        raise ValueError("Each camera needs the same nonzero number of time steps")
    patch_size = backbone.config.patch_size
    first_patch = 1 + backbone.config.num_register_tokens
    grid_frames = []
    for t in range(times):
        images = []
        for view in views:
            with Image.open(view[t]) as image:
                images.append(image.convert("RGB"))
        pixels = processor(images=images, return_tensors="pt").pixel_values
        if pixels.shape[-2] % patch_size or pixels.shape[-1] % patch_size:
            raise ValueError("Preprocessed image dimensions must be multiples of the DINO patch size")
        grid_h, grid_w = pixels.shape[-2] // patch_size, pixels.shape[-1] // patch_size
        tokens = backbone(pixel_values=pixels.to(backbone.device)).last_hidden_state[:, first_patch:]
        if tokens.shape[1] != grid_h * grid_w:
            raise ValueError("Unexpected DINO patch count after removing the CLS and register tokens")
        grid_frames.append(tokens.reshape(len(views), grid_h, grid_w, -1))
    return torch.stack(grid_frames).unsqueeze(0)


def save_preview(path, patches, views, camera_names, processor):
    """Plot the first timestep and its dense patches using one PCA basis across cameras."""
    grid = patches[0, 0].float()
    features = grid.flatten(0, 2)
    centered = features - features.mean(dim=0)
    _, _, axes = torch.pca_lowrank(centered, q=3, center=False)
    projected = centered @ axes
    lo, hi = torch.quantile(projected, torch.tensor([0.02, 0.98]), dim=0)
    colors = ((projected - lo) / (hi - lo).clamp_min(1e-8)).clamp(0, 1)
    colors = (colors.reshape(*grid.shape[:3], 3) * 255).round().byte()

    columns, thumb = min(3, len(views)), 150
    gap, pad, card_h = 12, 16, 204
    card_w = 2 * thumb + gap + 2 * pad
    rows = math.ceil(len(views) / columns)
    canvas = Image.new("RGB", (columns * card_w, 72 + rows * card_h + 32), "#f6f7f3")
    draw = ImageDraw.Draw(canvas)
    headline, label = ImageFont.load_default(size=25), ImageFont.load_default(size=14)
    draw.text((pad, 11), "DINOv3  /  patch features", font=headline, fill="#143937")
    draw.text((pad, 46), "Model input (left)   /   3 PCA components of patch tokens (right)",
              font=label, fill="#3e5755")
    mean = torch.tensor(processor.image_mean).view(3, 1, 1)
    std = torch.tensor(processor.image_std).view(3, 1, 1)
    for index, (view, name) in enumerate(zip(views, camera_names)):
        x = index % columns * card_w + pad
        y = index // columns * card_h + 74
        draw.text((x, y), name, font=label, fill="#135a57")
        with Image.open(view[0]) as source:
            pixels = processor(images=source.convert("RGB"), return_tensors="pt").pixel_values[0]
        pixels = ((pixels * std + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0)
        rgb = Image.fromarray(pixels.numpy()).resize((thumb, thumb), Image.Resampling.LANCZOS)
        pca = Image.fromarray(colors[index].numpy()).resize((thumb, thumb), Image.Resampling.NEAREST)
        canvas.paste(rgb, (x, y + 24))
        canvas.paste(pca, (x + thumb + gap, y + 24))
    draw.text((pad, canvas.height - 30), "One PCA basis across all views. Colors represent features, not class labels.",
              font=label, fill="#3e5755")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=DEFAULT_MODEL, help="Cached HF model ID or local snapshot")
    parser.add_argument("--view", action="append", nargs="+", type=Path, metavar="FRAME",
                        help="Chronological image paths for one camera; repeat per view")
    parser.add_argument("--save-patches", type=Path, help="Optional .pt file for frozen patch grids")
    parser.add_argument("--preview", type=Path, help="Optional PNG of model inputs and dense DINO features")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    views = args.view or sample_views()
    torch.manual_seed(0)
    processor = AutoImageProcessor.from_pretrained(args.weights, local_files_only=True, use_fast=True)
    backbone = AutoModel.from_pretrained(args.weights, local_files_only=True).to(args.device).eval()
    if backbone.config.model_type != "dinov3_vit":
        raise ValueError("--weights must identify a DINOv3 ViT checkpoint")
    patches = extract_patches(views, processor, backbone)
    del backbone
    module = SharedVisualEncoder(num_cameras=len(views), patch_channels=patches.shape[-1]).to(args.device).eval()
    heads = OfflineHeads().to(args.device).eval()
    with torch.inference_mode():
        shared = module.encode_patches(patches)
        waypoints, rgb = heads(shared)
    for name, tensor in (("pretrained DINO patches", patches), ("untrained shared slots", shared),
                         ("untrained waypoints", waypoints), ("untrained RGB probe", rgb)):
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite values in {name}")
        print(f"{name}: {tuple(tensor.shape)}")
    if args.save_patches:
        torch.save({"patches": patches.cpu(), "views": [[str(p) for p in v] for v in views],
                    "backbone": args.weights}, args.save_patches)
    if args.preview:
        names = [f"VIEW {i + 1}" for i in range(len(views))] if args.view else SAMPLE_CAMERAS
        save_preview(args.preview, patches.cpu(), views, names, processor)


if __name__ == "__main__":
    main()
