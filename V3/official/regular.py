"""Compare the two official draft runs and V3 in the 23 original windows.

python3 -B -m V3.official.regular [--check]
"""
from __future__ import annotations
import argparse

import numpy as np
from PIL import Image
from V3.evaluate import FROZEN, JOINT, pixels, read, require, sha
from V3.viewer import digest, png
from V3.occlusion.media import AMBER, DIM, MINT, WHITE, write
from .viewer import BASE, BLUE, RUN, V3

ARMS = ("anchor", "matched", "draft")
# A common 224 x 80 crop for all columns within each window. No resizing for scoring.
CROPS = {
    "x02349b157c70d92e-007": (105, 47, "看前车的尾灯和左侧货车边缘"),
    "x08c3beb63f52a916-002": (47, 97, "看左侧车流和前车轮廓"),
    "tr3": (150, 88, "看右侧白车的位置和车灯"),
}


def ranked():
    require(sha(JOINT/"score.json")==FROZEN[JOINT/"score.json"], "changed reference")
    source = {r["key"]:r for r in read(JOINT/"score.json")["original"]["windows"]}
    require(len(source)==23 and len({r["route"] for r in source.values()})==8,"wrong cohort")
    scores = {k:{} for k in source}
    inputs = {k:digest(np.load(V3/k/"input.npy",allow_pickle=False)) for k in source}
    for arm in ARMS:
        report = read(RUN/arm/"score47.json")
        require(report["arm"]==arm and not report["noncausal"] and
                set(report["groups"]["original"]["keys"])==source.keys(), "wrong scope")
        index = {row["key"]:row for row in report["windows"]}
        for key, ref in source.items():
            item = index[key]
            require(all(item[k]==ref[k] for k in ("route","cutoff","truth_sha256"))
                    and item["input_sha256"]==inputs[key],
                    f"mismatched sample {arm}/{key}")
            seq = [r["lpips"] for r in item["images"]["frames"]]
            require(len(seq)==8 and abs(np.mean(seq)-item["images"]["mean"]["lpips"])<1.e-8,
                    "inconsistent mean")
            scores[key][arm] = item
    ranking = sorted((rows["draft"]["images"]["mean"]["lpips"]-
                      rows["anchor"]["images"]["mean"]["lpips"],k)
                     for k,rows in scores.items())
    require(list(CROPS)==[ranking[i][1] for i in (0,11,22)], "wrong crop selection")
    return ranking,source,scores


def load(key, ref, records):
    truth = pixels(JOINT/"truth"/(key+".npy"))
    require(ref["truth_sha256"]==digest(truth) and digest(truth[0])==records["anchor"]["input_sha256"] and
            ref["raw_frame_indices"]==[ref["cutoff"]+i*2 for i in range(9)] and
            abs(ref["timestamps_s"][-1]-ref["timestamps_s"][0]-.8)<.025, "changed truth")
    clips = [truth]
    orig = read(V3/key/"result.json")
    draft = digest(pixels(V3/key/"draft.npy"))
    require(draft==orig["draft_sha256"] and orig["trace"]["method"]["steps"]==2, "changed V3")
    for arm in ARMS:
        path = (V3 if arm=="anchor" else RUN/arm)/key
        row = records[arm]
        require(sha(path/"result.json")==row["result_sha256"], "changed inference")
        if arm!="anchor":
            record = read(path/"result.json")
            require(record["source_rgb_sha256"]==draft and
                    record["steps"]==(4 if arm=="draft" else 2) and
                    record["target_c2w_m"]==orig["trace"]["target_c2w_m"], "changed input")
        clip = pixels(path/"rgb.npy")
        require(digest(clip)==row["rgb_sha256"], "changed prediction")
        clips.append(clip)
    return [Image.fromarray(clip[8]) for clip in clips]


def render():
    ranking,source,scores = ranked()
    canvas = Image.new("RGB",(1900,1870),BASE)
    count = sum(delta<0 for delta,_ in ranking)
    write(canvas,30,42,"常规路段，增加采样步数后有什么不同？",34,WHITE,bold=True)
    write(canvas,1870,42,"+0.8 秒    /    同一截止帧，三路都只读历史",25,MINT,right=True)
    write(canvas,30,98,f"LPIPS 衡量画面与实拍的感知差异，越小越好。官方 4 步在 {count} / 23 窗低于 V3。按两者差值从小到大排列，取第 1、12、23 窗。",23)
    labels = ["未来实拍","V3 原版   ·   2 步","官方读草稿   ·   2 步","官方读草稿   ·   4 步"]
    for j,label in enumerate(labels):
        write(canvas,30+464*j,158,label,26,[WHITE,BLUE,MINT,MINT][j],bold=True)
    for i,r in enumerate((0,11,22)):
        delta,key = ranking[r]
        ref,records = source[key],scores[key]
        x0,y0,guide = CROPS[key]
        title = ("改善最多","中位变化","变化最差")[i]
        y = 216+i*515
        color = MINT if delta<0 else AMBER
        write(canvas,30,y,f"{title}    ·    {key}",22,WHITE,bold=True)
        write(canvas,522,y,f"车速 {ref['speed_mps']:.1f} 米/秒　·　{guide}",21)
        write(canvas,1870,y,f"官方 4 步减 V3   {delta:+.4f}",23,color,right=True,bold=True)
        for j,tile in enumerate(load(key,ref,records)):
            x = 30+464*j
            canvas.paste(tile,(x,y+26))
            cut = tile.crop((x0,y0,x0+224,y0+80))
            canvas.paste(cut.resize((448,160),Image.Resampling.NEAREST),(x,y+287))
            label = f"截止原帧 {ref['cutoff']}   →   实拍原帧 {ref['raw_frame_indices'][-1]}"
            if j:
                im = records[ARMS[j-1]]["images"]
                label = f"8 帧均值  {im['mean']['lpips']:.4f}       末帧  {im['frames'][-1]['lpips']:.4f}"
            write(canvas,x,y+465,label,20,WHITE)
    write(canvas,30,1761,"先对比右两列。两列使用同一份 8 位草稿。V3 在取整前编码草稿，还会用视觉特征修正。差值和选窗依据都是 +0.1 至 +0.8 秒的 8 帧 LPIPS 均值。",21,WHITE)
    write(canvas,30,1811,"来源    comma2k19 开发录像    ·    8 条行程，23 窗    ·    展示 3 窗末帧，每张 448 × 256 像素，下方同一区域放大 2 倍    ·    车速取截止时刻记录。",21,DIM)
    return np.asarray(canvas)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = RUN/"regular.png"
    png(path, render(), args.check)
    print("23 windows ranked, 3 compared",path,sha(path))
