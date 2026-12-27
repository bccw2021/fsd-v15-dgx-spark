"""Compose unfiltered comparisons from the export's losslessly verified frames."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw

from V3.evaluate import require, sha
from V3.viewer import png
from V3.occlusion.media import AMBER, BASE, DIM, MINT, WHITE, WIDTH, HEIGHT, write
from V3.late.visual import SIDES


def names(data):
    return ("未来实拍", "上轮  daylight", "本轮  "+data["arm"])


def crops(canvas, folder, data):
    """A common crop in all three columns. Mark reference x coordinates outside the images."""
    selections = (
        ("curve-05", 5, 0, "DE", "左边深色车和后车，疑似局部遮挡"),
        ("curve-05", 6, 0, "DE", "看浅色后车是否仍在深色车旁"),
        ("curve-05", 5, 224, "BC", "桥下蓝灰车与白车"),
        ("curve-05", 8, 156, "BC", "桥下两车的位置与间距"),
        ("curve-07", 7, 0, "K", "左侧灰车后的浅灰车，疑似局部遮挡"),
        ("curve-07", 8, 224, "M", "看右侧白车是否偏离实拍位置"),
    )
    for r, (key, t, left, codes, caption) in enumerate(selections):
        w = data["cases"][key]
        f = w["frames"][t-1]
        y = 123+211*r
        write(canvas, 30, y, f"{key}   /   +0.{t} 秒   ·   原帧 {f['target']}   ·   {caption}", 19, WHITE)
        for j, side in enumerate(SIDES):
            x = 30+j*466
            with Image.open(folder/"frames"/key/f"{side}-{t}.png") as im:
                crop = im.crop((left, 90, left+224, 162))
                canvas.paste(crop.resize((448, 144), Image.Resampling.NEAREST), (x, y+29))
            scores = []
            for code in codes:
                item = next(m for m in w["review"] if m["code"] == code)
                l, _, right, _ = item["boxes"][t-5]
                cx = x+l+right-2*left
                require(x+4 <= cx < x+444, "invalid estimate centre")
                ImageDraw.Draw(canvas).polygon([(cx-5,y+18),(cx+5,y+18),(cx,y+27)],fill=AMBER)
                write(canvas, cx-5, y+182, code, 14, AMBER, bold=True)
                overlap = f["audit"][side].get(code)
                scores.append(f"{code} 未配对" if overlap is None else f"{code} {overlap:.3f}")
            if j:
                write(canvas, x+447, y, "   ·   ".join(scores), 18, MINT if j==2 else DIM, right=True)


def sheet(folder, data):
    canvas = Image.new("RGB", (WIDTH, 1485), BASE)
    write(canvas, 30, 33, "大右转   /   看两车间距和遮挡处的轮廓", 29, WHITE, bold=True)
    write(canvas, 1410, 35, "橙色三角指向实拍目视框中心。三列在同一位置放大 2 倍。", 19, right=True)
    for j, name in enumerate(names(data)):
        write(canvas, 30+j*466, 79, name, 23, MINT if j==2 else WHITE, bold=True)
    crops(canvas, folder, data)
    write(canvas, 30, 1396, "字母沿用实拍目视编号。D、E 是左侧前后车，B、C 是蓝灰车和白车，K 是灰车后的浅灰车，M 是右侧白车。", 19, WHITE)
    write(canvas, 30, 1428, "数字为生成检测框与实拍目视框的交并比。至少 0.50 算匹配。漏检或错位也会导致未配对。局部估框与自动召回分开计。", 18)
    write(canvas, 30, 1459, "V3   /   comma2k19 前视开发录像   ·   同一行程 2 窗   ·   各行同步裁剪   ·   YOLOv5s 分数 ≥ 0.35   ·   无独立车辆身份标签。", 18)
    return canvas


def movie_frame(folder, data, key, i):
    case = data["cases"][key]
    f = case["frames"][i]
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BASE)
    write(canvas, 30, 37, "车辆转过弯后的位置", 29, WHITE, bold=True)
    write(canvas, 350, 39, f"{key}   /   原帧 {case['cutoff']} → {f['target']}   /   相机请求右转 {f['request']:.2f}°", 21)
    write(canvas, 1410, 38, f"{'后四帧' if i>=4 else '前四帧'}   ·   +0.{i+1} 秒", 25, MINT if i>=4 else WHITE, right=True, bold=True)
    hint = {"curve-05":"注意桥下蓝灰车和白车的横向间距，再看左侧两车重叠处。",
            "curve-07":"注意左侧灰车后方的遮挡，再看右边白车是否偏离实拍位置。"}.get(key, "注意车身的大小、位置和路边轮廓。")
    write(canvas, 30, 84, hint+"上排为原图。下方两排分别放大左半和右半的同一高度带。", 19)
    for j, (side, name) in enumerate(zip(SIDES, names(data), strict=True)):
        x = 30+466*j
        write(canvas, x, 134, name, 23, MINT if j==2 else WHITE, bold=True)
        count = len(f["truth"])
        if j:
            observed = len(f[side]["pairs"])
            caption = f"匹配 {observed} / {count} 框" if count else f"生成 {len(f[side]['boxes'])} 框"
        else:
            caption = f"检测到 {count} 框"
        write(canvas, x+448, 134, caption, 17, right=True)
        with Image.open(folder/"frames"/key/f"{side}-{i+1}.png") as im:
            canvas.paste(im, (x,157))
            for k in (0,1):
                left = 224*k
                crop = im.crop((left,84,left+224,180))
                canvas.paste(crop.resize((448,192), Image.Resampling.NEAREST), (x,426+203*k))
        if not j:
            caption = f"越界 {f['outside']:,} 像素  ·  无来源 {f['void']:,} 像素"
        else:
            row = f[side]
            mae = "未测" if row["mae"] is None else f"{row['mae']:.2f}"
            extra = len(row["boxes"])-len(row["pairs"])
            caption = f"越界色差 {mae}  ·  额外预测框 {extra} 个"
        write(canvas, x, 851, caption, 19, DIM if j==0 else AMBER)
    write(canvas, 30, 902, "V3   /   comma2k19 · 5 个大右转 · 五倍慢放   /   自动框交并比 ≥ 0.50 配对   /   色差为 RGB 平均绝对误差，范围 0～255。", 18)
    return canvas


def media(folder, data, check):
    png(folder/"comparison.png", np.asarray(sheet(folder, data)), check)
    path = folder/"comparison.mp4"
    require(not path.is_symlink(), "linked video")
    keys = data["groups"]["large_right"]["keys"]
    require(len(keys) == 5 and set(keys) == {"curve-01","curve-03","curve-05","curve-07","curve-09"},
            "expected five right turns")
    if not check and not path.exists():
        with NamedTemporaryFile(dir=folder, suffix=".mp4", delete=False) as stream:
            tmp = Path(stream.name)
        try:
            cmd = ["ffmpeg", "-v", "error", "-y", "-filter_threads", "1", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-framerate", "2", "-i", "-",
                   "-vf", "fps=24", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", "2",
                   "-preset", "veryfast", "-crf", "15", "-movflags", "+faststart", str(tmp)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
                for key in ("curve-05", "curve-07", "curve-01", "curve-03", "curve-09"):
                    for i in range(8):
                        process.stdin.write(movie_frame(folder, data, key, i).tobytes())
            require(process.returncode == 0, "ffmpeg failed")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    stream = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,duration,nb_frames", "-of", "json", str(path)]))["streams"][0]
    require((stream["width"], stream["height"]) == (WIDTH, HEIGHT) and float(stream["duration"]) == 20
            and int(stream["nb_frames"]) == 480, "invalid comparison movie")
    return sha(path)
