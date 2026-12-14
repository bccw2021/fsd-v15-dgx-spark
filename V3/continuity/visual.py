"""Presentation media from the verified PNGs only. These files never enter the scorer."""
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from V3.evaluate import require, sha
from V3.viewer import png

SIZE = (1888, 828)
INK, MUTED, MINT, AMBER = "#f2f6ff", "#acc0d2", "#89f1ce", "#ffc394"


@lru_cache(None)
def font(size, bold):
    name = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{name}.ttc", size, index=2)


def compose(folder, data, key, i, movie):
    case = data["cases"][key]
    frame = case["frames"][i]
    out = Image.new("RGB", SIZE, "#101c28")
    pen = ImageDraw.Draw(out)

    def label(x, y, text, size=22, color=INK, *, right=False, bold=False):
        pen.text((x, y), text, font=font(size, bold), anchor="rm" if right else "lm", fill=color)

    label(24, 41, "转弯车辆逐帧核对", 32, bold=True)
    label(350, 43, f"V3   /   {key}   ·   截止帧 {case['cutoff']} → 原帧 {frame['target']}", 22, MUTED)
    label(1864, 42, f"请求右转 {frame['request']:.2f}°    记录 {frame['recorded']:.2f}°    +0.{i+1} 秒",
          24, MINT, right=True)
    left, top = frame["roi"]
    for col, (side, name) in enumerate(data["names"].items()):
        x = 24 + col * 464
        row = frame["views"][side]
        label(x, 102, name, 25, MINT if col in (0, 3) else INK, bold=True)
        label(x+448, 104, "仅作参照" if not col else side, 19, MUTED, right=True)
        with Image.open(folder / "frames" / key / f"{side}-{i+1}.png") as image:
            out.paste(image, (x, 132))
            crop = image.crop((left, top, left+112, top+64))
            out.paste(crop.resize((448, 256), Image.Resampling.NEAREST), (x, 400))
        pen.rectangle((x+left, 132+top, x+left+111, 132+top+63), outline=MINT, width=2)
        if not col:
            label(x, 692, "实拍目视框  ·  右侧银色车" if frame["manual"] else
                  f"实拍检测到 {len(row['boxes'])} 个车框", color=MUTED)
        elif frame["manual"]:
            hit = row["iou"] >= .5
            label(x, 692, f"右侧车 IoU  {row['iou']:.3f}   ·   "+("已匹配" if hit else "未匹配"),
                  color=MINT if hit else AMBER, bold=True)
        else:
            total = len(frame["views"]["truth"]["boxes"])
            label(x, 692, f"整帧匹配  {len(row['matched'])} / {total}" if total else "整帧无实拍车框",
                  color=MUTED)
    pen.line((24, 726, 1864, 726), fill="#355063", width=2)
    note = ("右侧车的检测框与实拍目视框交并比（IoU）达到 0.50 才算匹配。"
            if frame["manual"] else "整帧统计按实拍和生成检测框一对一匹配，交并比至少为 0.50。")
    label(24, 758, "下排将绿框内同一位置放大 4 倍。"+note+"匹配不能确认车辆身份。", 21)
    speed = "5 个大右转，五倍慢放" if movie else "大右转末帧"
    hist = case["history"]
    used = [t["id"].split("/")[-1] for t in hist["tracks"] if t["centre"]]
    note = ("参与条件的窗口内 ID  " + ("、".join(used) or "无")) if hist["active"] else "未调用新增历史 ID"
    label(24, 798, f"comma2k19 单前视   /   {speed}   /   未来实拍仅作评分与对照。重复开发样本。", 19, MUTED)
    label(1864, 798, f"右列 {hist['steps']} 步  ·  {note}", 19, MINT, right=True)
    return out


def media(folder, data, check):
    still = compose(folder, data, "curve-01", 7, False)
    png(folder / "curve-01.png", np.asarray(still), check)
    movie = folder / "comparison.mp4"
    require(not movie.is_symlink(), "linked video")
    keys = data["groups"]["large_right"]["keys"]
    require(len(keys) == 5 and "curve-01" in keys, "wrong large turn scope")
    if not check:
        with NamedTemporaryFile(dir=folder, suffix=".mp4", delete=False) as dst:
            tmp = Path(dst.name)
        try:
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "%dx%d" % SIZE, "-framerate", "2", "-i", "-", "-vf", "fps=24",
                   "-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", "2", "-preset",
                   "veryfast", "-crf", "16", "-movflags", "+faststart", str(tmp)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
                for key in keys:
                    for i in range(8):
                        p.stdin.write(compose(folder, data, key, i, True).tobytes())
            require(p.returncode == 0, "movie encoding failed")
            tmp.replace(movie)
        finally:
            tmp.unlink(missing_ok=True)
    meta = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,nb_frames,duration", "-of", "json", str(movie)]))["streams"][0]
    require((meta["width"], meta["height"]) == SIZE and int(meta["nb_frames"]) == 480
            and float(meta["duration"]) == 20, "incomplete video")
    return sha(movie)
