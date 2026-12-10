"""Score already saved V2 predictions on CPU, using the native comma2k19 video.

Example: python V2/score.py --run RUN --source-dir ORIGINAL_SEGMENT
Outputs RUN/evaluation/{report.html,scores.json,reference.npz,frames/}.
"""
from __future__ import annotations

import argparse
import hashlib
from html import escape
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from miniworld_online_ground_truth import trajectory_reference

NAMES = {'prediction': 'V2 · A(F) 起点', 'teacher': '相同条件 · 原 Wan 起点',
         'repeat_current': '重复当前帧', 'zero': '置零对照'}
CROP = (1, 105, 1163, 769)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_histories(record, anchor):
    checked = {}
    for key in ('history_frame_indices', 'video_history_frame_indices', 'driver_history_frame_indices',
                'encoder_frame_indices'):
        if key not in record:
            continue
        ids = np.asarray(record[key])
        require(ids.ndim == 1 and len(ids) > 0 and ids.dtype.kind in 'iu' and
                np.all(np.diff(ids.astype(np.int64)) > 0) and ids[0] >= 0 and ids[-1] == anchor,
                f'{key}: invalid window or future data in recorded input')
        checked[key] = ids.tolist()
    if 'encoder_history_groups' in record:
        expected = [list(range(end - 6, end + 1, 2)) for end in range(anchor - 30, anchor + 1, 10)]
        require(record['encoder_history_groups'] == expected, 'Encoder history misalignment')
        require(checked.get('history_frame_indices') == sorted({i for group in expected for i in group})
                and checked.get('video_history_frame_indices') == expected[-1]
                and checked.get('driver_history_frame_indices') == [group[-1] for group in expected],
                'Encoder/driver/video cutoff mismatch')
        checked['encoder_history_groups'] = expected
    return checked


def decode(source, indices):
    try:
        import av
    except ModuleNotFoundError:
        # PyAV is installed in the existing project environment on the Spark.
        venv = ROOT / f'.venvs/depth/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
        if not venv.is_dir():
            raise
        sys.path.append(str(venv))
        import av
    observed = {}
    with av.open(str(source / 'video.hevc'), format='hevc') as container:
        container.streams.video[0].thread_count = 1
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in indices:
                image = frame.to_image().convert('RGB')
                require(image.size == (1164, 874), 'Unexpected original image size')
                observed[idx] = np.asarray(image.crop(CROP).resize((448, 256), Image.Resampling.BILINEAR))
            if idx >= max(indices):
                break
    require(set(observed) == set(indices), 'Missing native target/anchor frame')
    return np.stack([observed[idx] for idx in indices])


def load_records(run, source):
    record = json.loads((run / 'prediction.json').read_text())
    anchor = record['anchor_frame_index']
    require(type(anchor) is int and anchor >= 0, 'Invalid anchor')
    # Container and host mount prefixes may differ. Check the full chunk/route/segment suffix.
    expected = Path(record['source_directory'])
    require(source.parts[-3:] == expected.parts[-3:], 'Source recording differs from prediction')
    arrays = {}
    with np.load(run / 'predictions.npz', allow_pickle=False) as output:
        for name in ('anchor_rgb', 'prediction', 'teacher', 'zero'):
            if name not in output:
                require(name not in ('prediction', 'anchor_rgb'), f'Missing output {name}')
                continue
            item = output[name]
            shape = (256, 448, 3) if name == 'anchor_rgb' else (9, 256, 448, 3)
            require(item.shape == shape and item.dtype == np.uint8, f'{name} must be lossless uint8 {shape}')
            arrays[name] = item
    observed_frame_numbers = check_histories(record, anchor)
    times = np.load(source / 'global_pose/frame_times', allow_pickle=False).reshape(-1)
    indices = [anchor + 2 * j for j in range(9)]
    require(indices[-1] < len(times), 'No complete +0.8s interval')
    video_times = times[indices]
    require(np.isfinite(video_times).all(), 'Nonfinite source video times')
    native_gaps = np.diff(times[anchor:indices[-1] + 1])
    require(np.all((native_gaps >= .025 - 1e-7) & (native_gaps <= .075 + 1e-7)), 'Native video time jump')
    pairing_error = video_times - video_times[0] - np.arange(9) / 10.
    require(np.all(np.abs(pairing_error) < .025 + 1e-7), 'Future image pairing exceeds 25 ms')
    for field in ('anchor_timestamp_s', 'source_timestamp_s'):
        if field in record:
            require(abs(record[field] - times[anchor]) <= 1e-6, 'Anchor timestamp mismatch')
    truth = decode(source, indices)
    require(np.array_equal(arrays.pop('anchor_rgb'), truth[0]), 'RGB anchor/source mismatch')
    arrays['repeat_current'] = np.repeat(truth[:1], 9, axis=0)
    return record, times, indices, pairing_error.tolist(), truth, arrays, observed_frame_numbers


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b) ** 2) / (255. ** 2)
    return float(-10 * np.log10(max(mse, 1e-12)))


def ssim(a, b):
    # Valid 11x11 separable Gaussian convolution, independent of SciPy.
    g = np.exp(-np.arange(-5, 6, dtype=np.float64) ** 2 / (2 * 1.5 ** 2))
    g /= g.sum()
    def blur(x):
        w = x.shape[1] - 10
        horiz = sum(weight * x[:, i:i + w] for i, weight in enumerate(g))
        h = x.shape[0] - 10
        return sum(weight * horiz[i:i + h] for i, weight in enumerate(g))
    x, y = a.astype(np.float64) / 255., b.astype(np.float64) / 255.
    mx, my = blur(x), blur(y)
    vx, vy = np.maximum(0, blur(x*x) - mx*mx), np.maximum(0, blur(y*y) - my*my)
    cov = blur(x*y) - mx*my
    return float(np.mean(((2*mx*my + .01**2) * (2*cov + .03**2)) /
                         ((mx*mx + my*my + .01**2) * (vx + vy + .03**2))))


def metric_loader():
    try:
        from measure_miniworld_perceptual import load_metric, lpips_frames
        model, identity = load_metric(ROOT / '.deps/miniworld')
    except (ImportError, FileNotFoundError) as exc:
        return None, {'status': 'unavailable', 'reason': str(exc)}
    def values(a, b):
        return lpips_frames(model, a.astype(np.float32) / 255., b.astype(np.float32) / 255., 2)
    return values, identity


def image_scores(truth, arrays):
    lpips, identity = metric_loader()
    scores = {}
    for name, image in arrays.items():
        perception = lpips(image, truth) if lpips else [None] * 9
        by_frame = [dict(psnr_db=psnr(a, b), ssim=ssim(a, b), lpips=distance)
                    for a, b, distance in zip(image, truth, perception)]
        future = by_frame[1:]
        mean = {key: float(np.mean([row[key] for row in future])) if future[0][key] is not None else None
                for key in future[0]}
        scores[name] = dict(anchor_reconstruction=by_frame[0], future_frames=future, future_mean=mean)
    return scores, identity


def driver_score(record, source, times):
    anchor = record['anchor_frame_index']
    if anchor + 80 >= len(times) or not record.get('driver'):
        return {'status': 'unavailable', 'reason': '缺少已保存的轨迹或完整四秒参考'}
    for name in ('global_pose/frame_positions','global_pose/frame_orientations',
                 'processed_log/CAN/speed/t','processed_log/CAN/speed/value'):
        if not (source / name).is_file():
            return {'status':'unavailable', 'reason':f'缺少原始记录 {name}'}
    ref = trajectory_reference(source, anchor, anchor + 80)
    driver = record['driver']
    paths, scores = np.asarray(driver['trajectories']), np.asarray(driver['scores'])
    require(paths.shape == (3, 8, 2) and scores.shape == (3,) and np.isfinite(paths).all()
            and np.isfinite(scores).all(), 'Invalid driving outputs')
    selected = driver['selected']
    require(type(selected) is int and selected == int(np.argmax(scores)), 'Driver selection differs from saved scores')
    ids = np.array([anchor - 30, anchor - 20, anchor - 10, anchor])
    require(ids[0] >= 0, 'Missing past four driver observations')
    if 'driver_history_frame_indices' in record:
        require(np.array_equal(ids, record['driver_history_frame_indices']), 'Driver history misalignment')
    hist_t = times[ids]
    can_dir = source / 'processed_log/CAN/speed'
    tc, vc = (np.load(can_dir / name, allow_pickle=False).reshape(-1) for name in ('t', 'value'))
    require(tc.size == vc.size and np.isfinite(tc).all() and np.all(np.diff(tc) >= 0), 'Invalid CAN series')
    past = np.searchsorted(tc, hist_t, side='right') - 1
    require(past.min() >= 0 and np.all(hist_t - tc[past] <= .100001) and np.all(hist_t >= tc[past])
            and np.isfinite(vc[past]).all(), 'Missing timely past CAN')
    if 'history_timestamp_s' in driver:
        require(np.allclose(hist_t, driver['history_timestamp_s'], rtol=0, atol=1e-6), 'Driver source timestamps mismatch')
    if 'history_speed_mps' in driver:
        require(np.allclose(vc[past], driver['history_speed_mps'], rtol=0, atol=1e-5), 'Driver source speeds mismatch')
    for key in ('speed_timestamp_s', 'history_speed_timestamp_s'):
        if driver.get(key) is not None:
            require(np.allclose(tc[past], driver[key], rtol=0, atol=1e-6), 'Driver past CAN timestamp mismatch')
    speed = float(vc[past[-1]])
    baseline = np.column_stack((speed*np.arange(1, 9)*.5, np.zeros(8)))
    target = np.array(ref['target_xy_m'])
    distance = np.linalg.norm(paths - target, axis=-1)
    base_err = np.linalg.norm(baseline - target, axis=-1)
    return dict(status='paired', selected=selected, trajectories=paths.tolist(), scores=scores.tolist(),
                reference_xy_m=target.tolist(), baseline_xy_m=baseline.tolist(), top1_ADE_m=float(distance[selected].mean()),
                top1_FDE_m=float(distance[selected, -1]), baseline_ADE_m=float(base_err.mean()),
                baseline_FDE_m=float(base_err[-1]), coverage_min_ADE_m=float(distance.mean(axis=1).min()),
                future_frames=ref['future_frame_indices'], alignment_error_s=ref['alignment_error_s'],
                can_timestamps_s=tc[past].tolist(), history_speed_mps=vc[past].tolist(), history_frames=ids.tolist(),
                raw_reference_sha256=ref['raw_sha256'], coordinate=ref['coordinate'], reference_kind=ref['reference_kind'])


def trajectory_svg(d):
    if d['status'] != 'paired':
        return '<p>轨迹未测。</p>'
    groups = [('记录轨迹', d['reference_xy_m'], '#17242e'), ('V2 首选', d['trajectories'][d['selected']], '#146455'),
              ('恒速', d['baseline_xy_m'], '#c66813')]
    xmax = max(1, max(x for _, line, _ in groups for x, y in line))
    xmin = min(0, min(x for _, line, _ in groups for x, y in line))
    ymax = max(1, max(abs(y) for _, line, _ in groups for x, y in line))
    def point(x,y):
        return f'{62+850*(x-xmin)/(xmax-xmin):.1f},{116-70*y/ymax:.1f}'
    svg = ['<svg viewBox="0 0 950 170" role="img" aria-label="预测与记录轨迹叠图">',
           '<path d="M62 116H912" stroke="#aaa" stroke-dasharray="3 3"/>']
    for idx,(name,coordinates,color) in enumerate(groups):
        points = ' '.join(point(x,y) for x,y in [[0,0],*coordinates])
        svg.append(f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="2.5"/>')
        svg.append(f'<text x="{62+idx*165}" y="28" fill="{color}">{name}</text>')
    svg.append(f'<text x="62" y="164">前方 x：{xmin:.1f}～{xmax:.1f} 米；左方 y：±{ymax:.1f} 米。两轴比例不同。</text></svg>')
    return ''.join(svg)


def fmt(value):
    return '未测' if value is None else f'{value:.4f}'


def report(out, data, truth, arrays):
    folder = out/'frames'
    folder.mkdir()
    images = dict(prediction=arrays['prediction'], truth=truth,
                  repeat_current=arrays['repeat_current'])
    if 'teacher' in arrays: images['teacher'] = arrays['teacher']
    if 'zero' in arrays: images['zero'] = arrays['zero']
    error = np.abs(arrays['prediction'].astype(np.int16) - truth).mean(axis=-1)
    heat = np.minimum(error/64, 1)
    images['error'] = np.round(255 * np.stack([heat, heat*.30, heat*.10], axis=-1)).astype(np.uint8)
    for key, group in images.items():
        for i, image in enumerate(group):
            Image.fromarray(image).save(folder/f'{key}-{i}.png')
    labels = {**NAMES, 'truth':'同一原帧实拍', 'error':'V2 与实拍的绝对误差'}
    cards = ''.join(f'<figure><img data-key="{key}" src="frames/{key}-1.png" alt="{labels[key]}"><figcaption>{labels[key]}</figcaption></figure>' for key in images)
    stats = data['image_scores']
    methods = list(stats)
    rows = ''.join(f'<tr><td>{NAMES[name]}</td>'+''.join(f'<td>{fmt(stats[name]["future_mean"][k])}</td>'
                   for k in ('ssim','lpips','psnr_db'))+'</tr>' for name in methods)
    reconstruction = ''.join(f'<tr><td>{NAMES[n]}</td><td>{fmt(stats[n]["anchor_reconstruction"]["ssim"])}</td><td>{fmt(stats[n]["anchor_reconstruction"]["psnr_db"])}</td></tr>'
                             for n in methods if n != 'repeat_current')
    eachrow = ''.join(f'<tr><td>{i/10:+.1f}</td><td>{NAMES[n]}</td>'+''.join(f'<td>{fmt(stats[n]["future_frames"][i-1][k])}</td>'
                      for k in ('ssim','lpips','psnr_db'))+'</tr>' for i in range(1,9) for n in methods)
    d = data['driver']
    drive = (f'<p>模型选择第 {d["selected"]+1} 条。首选平均距离误差 {d["top1_ADE_m"]:.2f} 米，终点 {d["top1_FDE_m"]:.2f} 米。恒速基线分别为 {d["baseline_ADE_m"]:.2f} 米和 {d["baseline_FDE_m"]:.2f} 米。按记录选出的最佳候选平均误差 {d["coverage_min_ADE_m"]:.2f} 米，仅用于检查候选覆盖。</p>'
             if d['status']=='paired' else '<p>轨迹参考未配对。</p>')
    source = escape(str(data['source_directory']))
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>V2 同一窗口核验</title>
<style>body{{max-width:1080px;margin:auto;padding:26px;background:#fafbf9;color:#19312f;font:17px/1.7 system-ui,sans-serif}}h1,h2{{line-height:1.32}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:12px}}figure{{margin:0}}img,svg{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;margin:10px 0}}td,th{{padding:6px 10px;border-bottom:1px solid #ccd8d1;text-align:left}}input{{max-width:75%;width:320px}}small{{overflow-wrap:anywhere}}</style>
<h1>V2 预测与同一时刻的实拍</h1><p>行程 {escape(data['route'])}，片段 {escape(data['segment'])}，原始锚点 {data['anchor_frame_index']}。此报告仅核验一个已知窗口。原 Wan 起点对照使用当前实拍，不使用未来实拍。此处未测浏览器发布时延。</p>
<label>目标时刻 <input type="range" id="horizon" min="0" max="8" step="1" value="1"><output id="time">+0.1 秒</output></label><div class="grid">{cards}</div>
<p>图 1　移动滑块，比较同一位置的车辆与车道线。0 秒是已知起点的重建。误差图按 RGB 绝对差的通道平均取色，黑色为 0，满亮度为 64 或以上（8 位色阶）。</p>
<h2>未来八帧平均</h2><table><tr><th>方法</th><th>SSIM ↑</th><th>LPIPS ↓</th><th>PSNR ↑（dB）</th></tr>{rows}</table>
<p>每个方法和同一帧实拍比较。第 0 帧排除。SSIM 表示结构相似度，LPIPS 表示感知距离，PSNR 表示由像素误差换算的峰值信噪比。LPIPS 缺少本地依赖时标为未测。像素来自 256 × 448 的无损 RGB。</p>
<details><summary>逐帧结果</summary><table><tr><th>秒</th><th>方法</th><th>SSIM</th><th>LPIPS</th><th>PSNR（dB）</th></tr>{eachrow}</table></details>
<h2>锚点重建</h2><table><tr><th>起点</th><th>SSIM ↑</th><th>PSNR ↑（dB）</th></tr>{reconstruction}</table><p>只比较解码后的第 0 帧与当前实拍。此项用于定位 A(F) 起点误差，不计入预测质量。</p>
<h2>未来四秒的驾驶轨迹</h2>{drive}{trajectory_svg(d)}<p>图 2　看模型首选与恒速线相对记录轨迹的距离。记录来自融合定位估计。驾驶分数表示匹配程度。</p>
<p><a href="scores.json">评分、时间配对与文件指纹</a> · <a href="reference.npz">无损参考</a></p><small>来源：{source}。图像指标逐帧计算，再对本窗口八帧求均值。融合位姿只在离线评分支路读取。</small>
<script>const s=document.getElementById('horizon');s.oninput=()=>{{for(const el of document.querySelectorAll('[data-key]'))el.src='frames/'+el.dataset.key+'-'+s.value+'.png';document.getElementById('time').textContent=Number(s.value)===0?'0 秒 · 起点重建':'+'+(Number(s.value)/10).toFixed(1)+' 秒';}};</script></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--source-dir', type=Path, required=True)
    args = p.parse_args()
    run, source = args.run.resolve(), args.source_dir.resolve()
    dest = run/'evaluation'
    if dest.exists():
        p.error(f'Evaluation already exists: {dest}')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    torch.set_num_threads(2)
    files = [run/'prediction.json', run/'predictions.npz']
    before = {f.name:digest(f) for f in files}
    record, times, indices, offsets, truth, arrays, history = load_records(run, source)
    source_hash = digest(source/'video.hevc')
    if 'source_video_sha256' in record:
        require(record['source_video_sha256'] == source_hash, 'Source file differs from producer checksum')
    if 'lossless_predictions_sha256' in record:
        require(record['lossless_predictions_sha256'] == before['predictions.npz'], 'Saved prediction checksum mismatch')
    scores, metric = image_scores(truth, arrays)
    driver = driver_score(record, source, times)
    require(before == {f.name:digest(f) for f in files}, 'Prediction files changed during scoring')
    data = dict(schema='v2-offline-window-score-v1', prediction_sha256=before,
                scope='One saved prediction, offline comparison; not an independent generalization test',
                route=source.parent.name, segment=source.name, source_directory=str(source),
                source_video_sha256=source_hash, anchor_frame_index=indices[0],
                anchor_timestamp_s=float(times[indices[0]]), native_frame_indices=indices, alignment_error_s=offsets,
                frame_times_sha256=digest(source/'global_pose/frame_times'), recorded_causal_history_indices=history,
                future_frame_input_audit='Only recorded history indices checked; this scorer cannot attest the producer memory path.',
                raw_rgb='uint8 crop [1,105,1163,769], bilinear 256x448; score only indices 1..8',
                ssim='float64 RGB /255, Gaussian 11 sigma 1.5, valid, population covariance',
                psnr='float64 RGB squared error, range 1, capped at 120 dB', lpips_identity=metric,
                image_scores=scores, driver=driver)
    stage = Path(tempfile.mkdtemp(prefix='.evaluation-', dir=run))
    try:
        np.savez_compressed(stage/'reference.npz', truth=truth)
        (stage/'scores.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        (stage/'report.html').write_text(report(stage, data, truth, arrays))
        stage.rename(dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(json.dumps({name:value['future_mean'] for name,value in scores.items()}, ensure_ascii=False))
    print(dest/'report.html')


if __name__ == '__main__':
    main()
