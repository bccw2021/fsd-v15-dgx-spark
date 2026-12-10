"""Create silent, synchronized videos. Scores always use native, uncompressed RGB."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

LABELS = {"original": "原版", "cache": "干净缓存", "velocity": "速度修正",
          "dense": "密集视角", "all": "全部优化"}
CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def probe(path, fps=10):
    obj = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_type,nb_read_frames,r_frame_rate,width,height,duration", "-of", "json", str(path)
    ]))
    if len(obj["streams"]) != 1:
        raise ValueError("Expected one video stream and no audio")
    info = obj["streams"][0]
    if (info["codec_type"] != "video" or info["nb_read_frames"] != "61"
            or info["r_frame_rate"] != f"{fps}/1" or abs(float(info["duration"]) - 61/fps) > .0001):
        raise ValueError(f"Video timing changed: {info!r}")
    return info


def encode(path, rgb, fps=10):
    """The public path is swapped only after the full output decodes and passes checks."""
    if len(rgb) != 61 or type(fps) is not int or fps < 1:
        raise ValueError("Expected 61 frames, positive integer fps")
    h, w, c = rgb[0].shape
    if c != 3 or h % 2 or w % 2:
        raise ValueError("Expected RGB with even image dimensions")
    path = Path(path)
    tmp = path.with_name(f".{path.stem}-{os.getpid()}.tmp.mp4")
    try:
        command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s:v", f"{w}x{h}", "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                   "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p", "-threads", "3",
                   "-movflags", "+faststart", str(tmp)]
        proc = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            for frame in rgb:
                if frame.shape != (h, w, 3) or frame.dtype != np.uint8:
                    raise ValueError("Inconsistent RGB frame shape or dtype")
                proc.stdin.write(frame.tobytes())
        finally:
            try:
                proc.stdin.close()
            finally:
                status = proc.wait()
        if status:
            raise RuntimeError(f"ffmpeg returned {status}")
        info = probe(tmp, fps)
        tmp.replace(path)
        return info
    finally:
        tmp.unlink(missing_ok=True)


def comparison(frames, case, fps):
    h, w = frames["original"].shape[1:3]
    gap, bar, top, foot = 10, 38, 56, 40
    W, H = w*3+4*gap, top+2*(h+bar+gap)+foot
    static = Image.new("RGB", (W, H), "#0e1e26")
    d = ImageDraw.Draw(static)
    font = lambda n: ImageFont.truetype(CJK, n, index=2)
    body, heading, note = font(19), font(24), font(16)
    cases = {"day": "白天", "night": "夜间", "nusc": "nuScenes"}
    paths = {"pan_left": "向左摇镜", "pan_right": "向右摇镜", "orbit_left": "向左环绕", "orbit_right": "向右环绕"}
    src, _, trajectory = case.partition("-")
    title = f"{cases.get(src, src)}  ·  {paths.get(trajectory, trajectory)}    /    {fps} 帧每秒"
    d.text((gap+6, 10), title, font=heading, fill="#f3fafb")
    d.text((gap+6, H-foot+3), "先对照车辆和标线的移动，再看新露出边缘是否闪动。首帧参照保持静止，其他五格同步播放。", font=note, fill="#b1c7cd")
    layout = []
    for i, (key, label) in enumerate([("start", "原版首帧  ·  静止参照"), *LABELS.items()]):
        x, y = gap+(i%3)*(gap+w), top+(i//3)*(bar+h+gap)
        d.rectangle((x, y, x+w-1, y+bar-1), fill="#104c4b" if key == "all" else "#213640")
        d.text((x+10, y+4), label, font=body, fill="#e9fffa")
        layout.append((key, x, y+bar))
    out = np.empty((61,H,W,3), np.uint8)
    for i, frame in enumerate(out):
        sheet = static.copy()
        d = ImageDraw.Draw(sheet)
        d.text((W-gap-6, top//2), f"第 {i:02d} / 60 帧    +{i/fps:.1f} 秒", font=body, fill="#83e2d3", anchor="rm")
        frame[:] = np.asarray(sheet)
        for key,x,y in layout:
            frame[y:y+h,x:x+w] = frames[key][i] if key != "start" else frames["original"][0]
    return out


def digest(p):
    with p.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    manifest = args.root/"videos.json"
    data = {"fps":args.fps, "source":digest(Path(__file__)), "videos":{}}
    old = json.loads(manifest.read_text()) if manifest.exists() else {}
    def write(filename, source, get_frames):
        key = str(filename.relative_to(args.root))
        prev = old.get("videos",{}).get(key, {})
        reuse = (filename.is_file() and old.get("source") == data["source"] and old.get("fps") == args.fps
                 and source == prev.get("inputs") and prev.get("sha256") == digest(filename))
        if args.check and not reuse:
            raise ValueError("Missing or changed video or source " + key)
        info = probe(filename, args.fps) if reuse else encode(filename, get_frames(), args.fps)
        data["videos"][key] = dict(inputs=source, sha256=digest(filename), probe=info)
        print("verified", key, flush=True)
    for case in sorted(args.root.iterdir()):
        frames, hashes = {}, {}
        for name in LABELS:
            src = case / name / "rgb.npy"
            if not src.is_file():
                continue
            frames[name] = np.load(src, allow_pickle=False, mmap_mode="r")
            hashes[name] = digest(src)
            write(src.parent/"video.mp4", {name:hashes[name]}, lambda: frames[name])
        if len(frames)==len(LABELS):
            if len({a.shape for a in frames.values()}) != 1:
                raise ValueError("Comparison source dimensions differ")
            write(case/"compare.mp4", hashes, lambda: comparison(frames, case.name, args.fps))
    if not data["videos"]:
        raise SystemExit("No clips available.")
    if args.check:
        if data != old:
            raise ValueError("Video manifest does not match sources")
    else:
        temp=manifest.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
        temp.replace(manifest)


if __name__ == "__main__":
    main()
