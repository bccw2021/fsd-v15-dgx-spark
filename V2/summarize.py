"""Summarize the four pre-registered V2 development windows after CPU scoring."""
from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path

import numpy as np

from .score import NAMES, digest, require

VIDEO = {'ssim': 'SSIM ↑', 'lpips': 'LPIPS ↓', 'psnr_db': 'PSNR ↑（dB）'}
DRIVING = ('top1_ADE_m', 'top1_FDE_m', 'baseline_ADE_m', 'baseline_FDE_m')
METHODS = ('prediction', 'teacher', 'repeat_current')
COLORS = ('#22529c', '#9b4e12', '#19674f')


def mean(values):
    seq = list(values)
    if any(v is None for v in seq):
        return None
    return float(np.mean(seq))


def aggregate(windows):
    return {
        'video': {m: {k: mean(w['video'][m][k] for w in windows) for k in VIDEO} for m in METHODS},
        'per_horizon': {
            m: {k: [mean(w['per_horizon'][m][k][j] for w in windows) for j in range(8)] for k in VIDEO}
            for m in METHODS},
        'driver': {k: mean(w['driver'][k] for w in windows) for k in DRIVING},
    }


def collect(run):
    rows = []
    for clip in ('day', 'night'):
        for anchor in (80, 480):
            window = run / f'{clip}-{anchor:06d}'
            score_path = window / 'evaluation/scores.json'
            score = json.loads(score_path.read_text())
            prediction = json.loads((window / 'prediction.json').read_text())
            require(score['anchor_frame_index'] == anchor == prediction['anchor_frame_index']
                    and prediction['clip'] == clip and score['route'] == prediction['route'], 'Unexpected window')
            require(score['prediction_sha256']['prediction.json'] == digest(window / 'prediction.json')
                    and score['prediction_sha256']['predictions.npz'] == digest(window / 'predictions.npz'),
                    'Prediction changed after evaluation')
            video = score['image_scores']
            require(all(m in video for m in METHODS), 'Missing matched Wan-seed or baseline comparison')
            require(score['driver']['status'] == 'paired', 'Driver reference unavailable')
            trace = prediction['shared_feature_trace']
            blocks = trace['per_block_condition_calls']
            require(trace['mapper_same_tensor'] and trace['driver_input_sha256'] == trace['anchor_sha256']
                    and trace['wan_rgb_encoder_calls_primary'] == 0 and trace['mapper_calls'] == 1
                    and blocks and all(n == trace['adapter_verified_calls'] > 0 for n in blocks),
                    'Missing recorded three-branch connection')
            rows.append(dict(clip=clip, route=score['route'], segment=score['segment'],
                             anchor_frame_index=anchor, report=f'{window.name}/evaluation/report.html',
                             scores_file_sha256=digest(score_path),
                             primary_compute_s=prediction['primary_compute_seconds'],
                             video={m:video[m]['future_mean'] for m in METHODS},
                             per_horizon={m:{k:[v[k] for v in video[m]['future_frames']] for k in VIDEO}
                                          for m in METHODS},
                             driver={k:score['driver'][k] for k in DRIVING},
                             max_abs_pairing_ms=max(1e3 * abs(x) for x in score['alignment_error_s']),
                             max_abs_trajectory_pairing_ms=max(1e3 * abs(x) for x in score['driver']['alignment_error_s']),
                             seed_mse=prediction['control']['seed_mse'], trace=trace))
    require(len({r['route'] for r in rows}) == 2, 'Expected two distinct development routes')
    per_route = {route: aggregate([r for r in rows if r['route'] == route]) for route in sorted({r['route'] for r in rows})}
    results = aggregate(list(per_route.values()))
    timings = [r['primary_compute_s'] for r in rows]
    timing = {'median_s':float(np.median(timings)), 'p95_s':float(np.percentile(timings, 95)),
              'min_s':float(np.min(timings)), 'max_s':float(np.max(timings)),
              'method':'Four primary compute timings. Includes first window. Linear percentile; excludes input decoding, scoring and browser.'}
    return dict(scope='Frozen development windows, not independent test data. No browser latency measurement.',
                sampling='8 future frames per window; 2 windows per route; 2 routes with equal weight',
                plan_sha256=digest(Path(__file__).with_name('evaluation-plan.md')), windows=rows, routes=per_route,
                route_mean=results, timing=timing)


def number(value):
    return '未测' if value is None else f'{value:.4f}'


def graph(data, key, title):
    series = [data[m][key] for m in METHODS]
    if any(v is None for curve in series for v in curve):
        return '<p>该曲线未测。</p>'
    low = min(min(s) for s in series)
    high = max(max(s) for s in series)
    span = high-low if high>low else 1
    def y(value):
        return 152 - 96*(value-low)/span
    def x(j):
        return 65 + j*70
    parts = [f'<svg viewBox="0 0 610 201" role="img" aria-label="{title}">']
    for k in (0, .5, 1):
        value = low + k*span
        parts.append(f'<path d="M65 {y(value):.2f}H555" stroke="#d9deda"/>'
                     f'<text x="60" y="{y(value)+4:.2f}" text-anchor="end">{value:.3f}</text>')
    for j in range(8):
        parts.append(f'<text x="{x(j)}" y="174" text-anchor="middle">+{(j+1)/10:.1f}</text>')
    for n,(curve,color) in enumerate(zip(series,COLORS)):
        pts = ' '.join(f'{x(j)},{y(v):.2f}' for j,v in enumerate(curve))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.6"/>'
                     f'<text x="{55+168*n}" y="28" fill="{color}">{NAMES[METHODS[n]]}</text>')
    parts.append('<text x="550" y="194" text-anchor="end">未来时间（秒）</text></svg>')
    return ''.join(parts)


def render(data):
    windows, result, timing = data['windows'], data['route_mean'], data['timing']
    route_table = []
    for label,g in [('两行程等权',result),
                    *[(r,group) for r,group in data['routes'].items()]]:
        for method in METHODS:
            route_table.append(f'<tr><td>{escape(label)}</td><td>{NAMES[method]}</td>'+
                               ''.join(f'<td>{number(g["video"][method][k])}</td>' for k in VIDEO)+'</tr>')
    drive_rows = []
    for label,g in [('两行程等权',result),*data['routes'].items()]:
        drive_rows.append(f'<tr><td>{escape(label)}</td>'+''.join(f'<td>{number(g["driver"][k])}</td>' for k in DRIVING)+'</tr>')
    failures = min(windows,key=lambda w:w['video']['prediction']['ssim']-w['video']['repeat_current']['ssim'])
    links = []
    for w in windows:
        clip = '白天' if w['clip']=='day' else '夜间'
        links.append(f'<tr><td><a href="{w["report"]}">{clip} · 原帧 {w["anchor_frame_index"]}</a></td>'
                     f'<td>{escape(w["route"])} / {escape(w["segment"])}</td><td>{number(w["primary_compute_s"])}</td>'
                     f'<td>{number(w["max_abs_pairing_ms"])}</td></tr>')
    plots = ''.join(f'<figure><h3>{title}</h3>{graph(result["per_horizon"],key,title)}'
                    f'<figcaption>图 {i+1}　看模型曲线与重复当前帧的差距。各点取同一预测时长的行程等权均值。</figcaption></figure>'
                    for i,(key,title) in enumerate(VIDEO.items()))
    compare = []
    for key in VIDEO:
        v=result['video']['prediction'][key]
        base=result['video']['repeat_current'][key]
        count = sum(1 for w in windows if w['video']['prediction'][key] is not None and
                    ((w['video']['prediction'][key] < w['video']['repeat_current'][key]) if key=='lpips'
                     else (w['video']['prediction'][key] > w['video']['repeat_current'][key])))
        compare.append(f'{VIDEO[key].split(" ")[0]} 优于基线 {count}/4 窗' if v is not None and base is not None
                       else f'{VIDEO[key].split(" ")[0]} 未测')
    return f"""<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V2 四个固定窗口的核验结果</title><style>body{{max-width:1100px;margin:auto;padding:25px;color:#203530;background:#fbfcfa;font:16px/1.65 system-ui,sans-serif}}h1,h2,h3{{line-height:1.25}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{border-bottom:1px solid #ced8d2;text-align:left;padding:6px}}figure{{margin:15px 0 24px}}svg{{width:min(96%,760px);display:block;height:auto}}svg text{{font:13px system-ui}}a{{color:#135989}}.scroll{{overflow-x:auto}}</style>
<h1>V2 预测核验</h1><p>{'。'.join(compare)}。窗口来自白天和夜间两条已知开发行程。共同独立测试仍缺。点击任一窗口可逐帧对比实拍。</p>
<div class="scroll"><table><tr><th>同步画面与轨迹</th><th>comma2k19 行程 / 片段</th><th>主路径计算（秒）</th><th>画面最大配对误差（毫秒）</th></tr>{''.join(links)}</table></div>
<h2>未来八帧的画质</h2><p>SSIM 衡量画面结构相似度。LPIPS 衡量感知差异。PSNR 将像素误差换算成分贝。原 Wan 起点对照只使用截止时刻的一张实拍，同时保持噪声、视觉条件、权重和采样器一致。</p>
<div class="scroll"><table><tr><th>范围</th><th>方法</th><th>SSIM ↑</th><th>LPIPS ↓</th><th>PSNR ↑（dB）</th></tr>{''.join(route_table)}</table></div>
<p>每窗只统计 8 张未来图像。两窗在行程内等权，两条行程再等权。共 4 窗、32 个未来时刻。原始锚点重建单列在各窗口中。模型相对重复当前帧的 SSIM 差最小的窗口为<a href="{failures['report']}">原帧 {failures['anchor_frame_index']}（{escape(failures['clip'])}）</a>。</p>
{plots}<h2>未来四秒的驾驶轨迹</h2><p>ADE 表示八个未来点的平均距离误差。FDE 表示最后一点的距离误差。单位均为米。首选轨迹依据模型分数选择。恒速线从截止时刻已知的车速外推。参考轨迹来自融合定位。</p>
<div class="scroll"><table><tr><th>范围</th><th>首选 ADE</th><th>首选 FDE</th><th>恒速 ADE</th><th>恒速 FDE</th></tr>{''.join(drive_rows)}</table></div>
<h2>计算时间</h2><p>四窗的中位数为 {timing['median_s']:.2f} 秒，P95 为 {timing['p95_s']:.2f} 秒。统计包含首窗。计时从计算编码特征开始，到解码结果回到 CPU 结束。原视频读取、权重载入、独立评分和浏览器显示耗时均未计入。本轮是离线核验。</p>
<p><a href="summary.json">查阅逐窗数值、文件指纹与共享特征调用记录</a></p></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    run = p.parse_args().run.resolve()
    data = collect(run)
    targets = (run/'index.html',run/'summary.json')
    if any(f.exists() for f in targets):
        p.error('Summary exists, choose a fresh run')
    html=render(data)
    body=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    for path, content in zip(targets,(html,body)):
        with path.open('x') as f:
            f.write(content)
    print(targets[0])


if __name__ == '__main__':
    main()
