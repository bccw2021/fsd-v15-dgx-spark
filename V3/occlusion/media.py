"""Read only the losslessly checked PNGs. All annotations are outside the image."""
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw

from V3.evaluate import require, sha
from V3.viewer import png
from V3.visibility.visual import font
from V3.late.visual import SIDES

WIDTH, HEIGHT = 1440, 934
BASE, WHITE, DIM, MINT, AMBER = "#0d2131", "#eff6fc", "#b3c8da", "#7eead1", "#ffd099"


def write(canvas, x, y, text, size=20, color=DIM, *, bold=False, right=False):
    ImageDraw.Draw(canvas).text((x, y), text, anchor="rm" if right else "lm", font=font(size, bold), fill=color)


def names(data):
    return ("未来实拍", "上轮  smooth", "本轮  "+data["arm"])


def score(row, frame):
    count = len(frame["truth"])
    if not count:
        return f"无实拍框 · 生成 {len(row['boxes'])} 框"
    return f"匹配 {len(row['pairs'])} / {count}   ·   多出 {len(row['boxes'])-len(row['pairs'])} 框"


def sheet(folder, data):
    """Same unscaled crop and time for a congested road, a night turn and the right edge."""
    canvas = Image.new("RGB", (WIDTH, 878), BASE)
    write(canvas, 30, 38, "大右转末帧   /   +0.8 秒", 30, WHITE, bold=True)
    write(canvas, 1410, 40, "按整帧计数   ·   三列使用相同的原图截取位置，未锐化", 20, right=True)
    for j, name in enumerate(names(data)):
        write(canvas, 30+466*j, 94, name, 24, MINT if j == 2 else WHITE, bold=True)
    for i, (key, focus) in enumerate((("curve-05", "看红车与桥下的车"),
                                      ("curve-03", "看白车的位置与高度"),
                                      ("curve-07", "看灰车与右边缘"))):
        frame = data["cases"][key]["frames"][7]
        for j, side in enumerate(SIDES):
            x, y = 30+466*j, 133+222*i
            caption = f"{key}  ·  原帧 {frame['target']}  ·  {focus}" if j == 0 else score(frame[side], frame)
            write(canvas, x, y, caption, 18, MINT if j == 2 else DIM)
            with Image.open(folder/"frames"/key/f"{side}-8.png") as im:
                canvas.paste(im.crop((0, 38, 448, 208)), (x, y+20))
    write(canvas, 30, 805, "同一时刻从左至右比较。注意车的位置、大小和被遮挡后的轮廓。生成框未配对也可能由错位或漏检造成。", 19, WHITE)
    write(canvas, 30, 844, "V3   /   comma2k19 前视开发录像中的 3 个窗口   /   YOLOv5s 分数 ≥ 0.35，交并比 ≥ 0.50，逐帧一对一配对。", 18)
    return canvas


def movie_frame(folder, data, key, i):
    case = data["cases"][key]
    f = case["frames"][i]
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BASE)
    write(canvas, 30, 37, "转弯后，车还在吗？", 30, WHITE, bold=True)
    write(canvas, 365, 40, f"{key}   /   截止原帧 {case['cutoff']} → {f['target']}   /   请求右转 {f['request']:.2f}°", 21)
    write(canvas, 1410, 38, f"预测 +0.{i+1} 秒", 27, MINT, right=True, bold=True)
    write(canvas, 30, 84, "看两侧车辆的位置和轮廓。上排为整图。中排放大左半，下排放大右半。每列取景坐标一致。", 19)
    for j, (side, name) in enumerate(zip(SIDES, names(data), strict=True)):
        x = 30+466*j
        write(canvas, x, 134, name, 23, MINT if j == 2 else WHITE, bold=True)
        count = len(f["truth"])
        caption = f"检测到 {count} 框" if j == 0 else score(f[side], f)
        write(canvas, x+448, 134, caption, 17, right=True)
        with Image.open(folder/"frames"/key/f"{side}-{i+1}.png") as im:
            canvas.paste(im, (x, 157))
            for k in (0, 1):
                left = k*224
                crop = im.crop((left, 84, left+224, 180))
                canvas.paste(crop.resize((448, 192), Image.Resampling.NEAREST), (x, 426+203*k))
        if not j:
            caption = f"越界 {f['outside']:,} 像素  ·  无来源 {f['void']:,} 像素"
        else:
            row = f[side]
            mae = "未测" if row["mae"] is None else f"{row['mae']:.2f}"
            edge = "未测" if row["edge"] is None else f"{row['edge']:.2f}"
            caption = f"越界色差 {mae}  ·  边缘误差 {edge} 码值/像素"
        write(canvas, x, 851, caption, 19, DIM if j == 0 else AMBER)
    write(canvas, 30, 902, "V3   /   comma2k19 · 5 个大右转 · 五倍慢放   /   交并比 ≥ 0.50 配对   /   色差为 RGB 平均绝对误差，范围 0～255。", 18)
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
                for key in keys:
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
