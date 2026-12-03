"""用工作区的 Depth Pro 2 权重从单张 RGB 图像估计光轴深度（米）。"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent / "Depth Pro 2"
sys.path.insert(0, str(ROOT / "code" / "src"))

from depth_pro_2 import DepthPro2, load_rgb
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator
from depth_pro_2.utils import default_device


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="输入图片。请先按相机标定结果校正畸变。")
    parser.add_argument("output", type=Path, help="输出 .npy 文件。数组大小与送入模型的图像相同。")
    parser.add_argument("--fx", type=float, help="原图摆正后的水平焦距（像素）。未给定时先读 EXIF，再估计焦距。")
    parser.add_argument("--width", type=int, help="模型输入宽度（像素）。默认使用原图。高度按原图比例计算。")
    parser.add_argument("--model", choices=["S", "B", "L", "H"], default="S", help="本地模型大小。H 对应 H+。")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], help="默认使用可用的图形处理器，否则使用 CPU。")
    parser.add_argument("--disable-tf32", action="store_true",
                        help="在 CUDA 上禁用 TF32，供跨设备参考深度核对；不保证逐像素一致。")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npy":
        parser.error("输出路径须以 .npy 结尾。")
    if args.width is not None and args.width < 1:
        parser.error("输入宽度须为正整数。")
    if args.fx is not None and (not math.isfinite(args.fx) or args.fx <= 0):
        parser.error("焦距须为有限正数。")

    device = torch.device(args.device) if args.device else default_device()
    if args.disable_tf32 and device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    image, exif_fx = load_rgb(args.image)
    source_height, source_width = image.shape[:2]
    width = args.width or source_width
    if width != source_width:
        height = max(1, round(source_height * width / source_width))
        image = np.array(Image.fromarray(image).resize((width, height), Image.Resampling.LANCZOS))
    x = to_normalized_tensor(image, device)

    fx = args.fx if args.fx is not None else exif_fx
    if fx is None:
        focal = FOVEstimator(torch.float32)
        focal_dir = ROOT / "models" / "DepthPro2-focal"
        focal.load_state_dict(load_file(str(focal_dir / "model.safetensors")), strict=True)
        fx = focal.eval().to(device).focal_length_px(x[None]).item()
        fx_source = "模型估计"
        del focal
    else:
        fx *= width / source_width
        fx_source = "用户标定" if args.fx is not None else "EXIF 换算"

    weights_dir = ROOT / "models" / f"DepthPro2-{args.model}"
    model = DepthPro2.from_pretrained(str(weights_dir), strict=True, local_files_only=True)
    result = model.eval().to(device).infer(x, f_px=fx)
    depth = result["depth"].float().cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        np.save(file, depth, allow_pickle=False)
    print(f"{args.output}  {depth.shape[1]} × {depth.shape[0]}  float32  光轴深度（米）")
    print(f"模型 {args.model}，设备 {device}，原图 {source_width} × {source_height}，"
          f"输入焦距 {fx:.4f} 像素（{fx_source}）。保留无穷远值。")
    if device.type == "cuda":
        print(f"TF32: matmul={torch.backends.cuda.matmul.allow_tf32}, "
              f"cudnn={torch.backends.cudnn.allow_tf32}；模型精度={model.precision}。")


if __name__ == "__main__":
    main()
