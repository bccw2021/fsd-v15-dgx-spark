"""Diagnostic overlays, still and slow-motion video. Never imported by inference."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw

from V3.evaluate import require, sha
from V3.viewer import png
from V3.visibility.visual import font

SIDES = ("truth", "baseline", "trial")
SIZE = (1440, 964)
WHITE, DIM, MINT, AMBER = "#eff6fc", "#b3c8da", "#7eead1", "#ffd099"


def mask_png(path, mask, color, check):
    """Pixel-aligned translucent layer for the browser, transparent off the exact mask."""
    require(not path.is_symlink() and mask.shape == (256, 448), f"bad mask {path}")
    rgba = np.zeros((256, 448, 4), np.uint8)
    rgba[mask] = (*color, 98)
    if not check and not path.exists():
        with path.open("xb") as f:
            Image.fromarray(rgba).save(f, "PNG", compress_level=1)
    with Image.open(path) as decoded:
        require(decoded.mode == "RGBA" and decoded.format == "PNG" and np.array_equal(decoded, rgba),
                f"changed mask {path}")


def compose(folder, data, key, i, movie=False):
    case = data["cases"][key]
    f = case["frames"][i]
    canvas = Image.new("RGB", SIZE, "#102538")
    draw = ImageDraw.Draw(canvas)

    def text(x, y, content, size=21, fill=WHITE, *, bold=False, right=False):
        draw.text((x, y), content, anchor="rm" if right else "lm", font=font(size, bold), fill=fill)

    text(30, 37, "转弯后，车辆还在吗？", 30, bold=True)
    text(380, 40, f"{key}   /   原帧 {case['cutoff']} → {f['target']}   /   请求右转 {f['request']:.2f}°", 21, DIM)
    text(1410, 38, f"预测 +0.{i+1} 秒", 27, MINT, right=True, bold=True)
    text(30, 86, "同一批开发回放   ·   上排为整图，下方两排分别放大画面左半和右半的车辆高度带。各列取景坐标一致。", 19, DIM)
    real = len(f["truth"])
    for j, (side, name) in enumerate(zip(SIDES, ["未来实拍", "上轮  stable", "本轮  "+data["arm"]], strict=True)):
        x = 30+466*j
        text(x, 139, name, 24, MINT if j == 2 else WHITE, bold=True)
        caption = f"检测到 {real} 框" if not j else f"匹配 {len(f[side]['pairs'])} / {real} 框"
        text(x+448, 140, caption, 20, DIM, right=True)
        with Image.open(folder/"frames"/key/f"{side}-{i+1}.png") as im:
            canvas.paste(im, (x, 168))
            for k in (0, 1):
                left = k*224
                crop = im.crop((left, 84, left+224, 180))
                canvas.paste(crop.resize((448, 192), Image.Resampling.NEAREST), (x, 439+203*k))
        if not j:
            caption = f"新露出 {f['outside']:,} 像素 · 无来源 {f['void']:,} 像素"
        else:
            row = f[side]
            mae = "—" if row["mae"] is None else f"{row['mae']:.2f}"
            extra = len(row["boxes"])-len(row["pairs"])
            caption = f"新露出区色差 {mae}  ·  未配对预测 {extra} 框"
        text(x, 865, caption, 19, DIM if not j else AMBER)
    draw.line((30, 895, 1410, 895), fill="#395469", width=2)
    note = "5 个大右转 · 五倍慢放" if movie else "大右转 · 末帧"
    text(30, 927, f"V3   /   {note}   /   实拍仅供评估。按检测框交并比 ≥ 0.50 配对。漏检和错位都能导致失配，不能据此确认车辆身份。", 18, DIM)
    return canvas


def media(folder, data, check):
    still = compose(folder, data, "curve-07", 7)
    png(folder/"curve-07.png", np.asarray(still), check)
    path = folder/"comparison.mp4"
    require(not path.is_symlink(), "linked video")
    keys = data["groups"]["large_right"]["keys"]
    require(len(keys) == 5 and "curve-07" in keys, "expected five right turns")
    if not check:
        with NamedTemporaryFile(dir=folder, suffix=".mp4", delete=False) as stream:
            tmp = Path(stream.name)
        try:
            cmd = ["ffmpeg", "-v", "error", "-y", "-filter_threads", "1", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", "%dx%d" % SIZE, "-framerate", "2", "-i", "-",
                   "-vf", "fps=24", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", "2",
                   "-preset", "veryfast", "-crf", "15", "-movflags", "+faststart", str(tmp)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
                for key in keys:
                    for i in range(8):
                        p.stdin.write(compose(folder, data, key, i, True).tobytes())
            require(p.returncode == 0, "ffmpeg failed")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    stream = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,duration,nb_frames", "-of", "json", str(path)]))["streams"][0]
    require((stream["width"], stream["height"]) == SIZE and float(stream["duration"]) == 20
            and int(stream["nb_frames"]) == 480, "invalid comparison movie")
    return sha(path)
