"""Probe the selected interpreter, run a numerical kernel, and verify local model access."""
import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def profile_details(profile):
    if profile == "base":
        return {}
    if profile == "depth":
        import av
        import pillow_heif
        from safetensors import safe_open
        sys.path.insert(0, str(ROOT / "Depth Pro 2" / "code" / "src"))
        from depth_pro_2 import DepthPro2
        from timm import is_model

        weights = ROOT / "Depth Pro 2" / "models" / "DepthPro2-S" / "model.safetensors"
        with safe_open(weights, framework="pt", device="cpu") as handle:
            if not handle.keys():
                raise ValueError(f"No tensors in {weights}")
        if not is_model("vit_small_patch16_dinov3"):
            raise RuntimeError("timm is missing the DINOv3 ViT-S encoder")
        return {"class": DepthPro2.__name__, "timm": version("timm"),
                "huggingface_hub": version("huggingface-hub"), "av": av.__version__,
                "pillow_heif": version("pillow-heif")}
    from transformers import AutoConfig, AutoImageProcessor, AutoModel

    weights = ROOT / "weights" / "dinov3-vitl16"
    config = AutoConfig.from_pretrained(weights, local_files_only=True)
    if config.model_type != "dinov3_vit":
        raise RuntimeError(f"Unexpected local backbone: {config.model_type}")
    processor = AutoImageProcessor.from_pretrained(weights, local_files_only=True, use_fast=True)
    # A reduced model exercises the lazy imports without allocating ViT-L weights.
    config.hidden_size = 32
    config.intermediate_size = 64
    config.num_attention_heads = 4
    config.num_hidden_layers = 1
    model = AutoModel.from_config(config)
    return {"class": type(model).__name__, "processor": type(processor).__name__,
            "transformers": version("transformers"), "huggingface_hub": version("huggingface-hub")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("base", "depth", "dino"), default="base")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.exit(1, "CUDA unavailable. Check host nvidia-smi, docker --gpus all and the image.\n")

    x = torch.tensor([[1., 2.], [3., 4.]], device=device, requires_grad=True)
    result = x @ x.T
    result.sum().backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    torch.testing.assert_close(result.cpu(), torch.tensor([[5., 11.], [11., 25.]]))
    torch.testing.assert_close(x.grad.cpu(), torch.tensor([[8., 12.], [8., 12.]]))
    report = {"machine": platform.machine(), "python": sys.version.split()[0],
              "torch": str(torch.__version__), "torchvision": version("torchvision"),
              "compiled_cuda": torch.version.cuda, "device": str(device),
              "kernel_forward_backward": "pass", "profile": args.profile}
    if device.type == "cuda":
        report.update(gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability())
    report.update(profile_details(args.profile))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
