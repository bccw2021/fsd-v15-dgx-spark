"""Read only sealed inference outputs. Rebuild four comparisons and a local report."""
from html import escape
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from V2.atlas_factor.wide_eval import LINES, reference
from V2.atlas_views.make_video import CJK, encode, probe
from .shared import D, VAL, SEEDS, read, arm, sha
from .score import ARMS, loaded, regions, dispersion

NAMES = dict(base="上轮组合", memory="筛选历史", fill="筛选历史＋局部训练")
REASONS = dict(warp="跨帧误差", geometry="几何残差", coverage="光流覆盖", motion="位移",
               new="新区域跨帧误差", angle="转角", new_mae="新区域颜色",
               new_edge_mae="新区域边缘", overlap_mae="重合区颜色",
               overlap_edge_mae="重合区边缘", missing_mae="缺少支持区颜色")


def verify():
    result = read(D/'training/result.json')
    for name, value in result['sha'].items():
        assert sha(D/'training'/name) == value
    for name in ('config', 'log'):
        assert sha(D/'training'/f'{name}.json') == result[name]
    for file, h in read(D/'training/config.json')['code'].items():
        assert sha(Path(__file__).parent/file) == h
    for seed, h in read(D/'validation-complete.json').items():
        assert sha(D/f'seed-{seed}.json') == h
    assert len(read(D/'training/log.json')) == 24


def clip(key, scores, spread):
    _, K, wide, maps, poses = loaded(key)
    dest = D/'clips'
    dest.mkdir(exist_ok=True)
    video = dest/f'{key}.mp4'
    inputs = [D/key/a/'rgb.npy' for a in ARMS] + [D/key/arm('fill', s)/'rgb.npy' for s in SEEDS[1:]]
    arrays = [np.load(p, mmap_mode='r') for p in inputs]
    assert all(x.shape == (61,256,448,3) for x in arrays)
    for a in ARMS:
        assert read(D/key/a/'result.json')['rgb_sha'] == scores['records'][a]['rgb']
    canvas = Image.new('RGB', (1376,664), '#102638')
    pen = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(CJK, 19, index=2)
    body = ImageFont.truetype(CJK, 16, index=2)
    turn = '左摇' if key.endswith('left') else '右摇'
    pen.text((8,5),f'{key}   /   {turn} 30°    ·    同一截止实拍    ·    10 帧/秒',font=title,fill='#dafcf1')
    for j, label in enumerate(['同刻参照   /   斜线处未测', NAMES['base'], NAMES['memory'],
                               NAMES['fill'], '三次生成的波动   /   0–40 色阶', '三次生成的平均绝对误差   /   0–80 色阶']):
        pen.text((8+j%3*456,38+j//3*295),label,font=body,fill='#fff')
    pen.text((8,630),'看下排中图与右图的亮区是否重合。只检查实拍可核验且缺少历史支持的区域。灰色不计分，越亮表示数值越大。',font=body, fill='#c8e0f4')

    def frame(i):
        ref, mask = reference(wide,K,poses[i])
        keep = regions(mask,maps,i)['missing'] if i else np.zeros_like(mask['new'])
        v, std, err = dispersion(np.stack([x[i] for x in arrays[2:]]),ref,keep)
        if i:
            assert v['spread'] == spread['fill']['rows'][i-1]['spread']
        cells = [np.where(mask['unknown'][...,None],LINES,ref)] + [x[i] for x in arrays[:3]]
        for m, limit in ((std,40),(err,80)):
            hot = np.clip(m[...,None]/limit,0,1)
            heat = (np.array([5,12,38])+hot*np.array([250,200,30])).astype('uint8')
            cells.append(np.where(keep[...,None],heat,np.array([53,64,80],np.uint8)))
        image = canvas.copy()
        for j, rgb in enumerate(cells):
            image.paste(Image.fromarray(rgb), (8+j%3*456,66+j//3*295))
        ImageDraw.Draw(image).text((1366,5),f'第 {i:02d} 帧     {i/10:.1f} 秒     请求 {i/2:g}°',
                                   font=title,fill='white',anchor='ra')
        if i == 60:
            image.save(video.with_suffix('.png'))
        return np.array(image)
    info = encode(video,[frame(i) for i in range(61)])
    assert info == probe(video)
    print(key, info['nb_read_frames'], flush=True)
    return dict(video=sha(video), still=sha(video.with_suffix('.png')), info=info,
                inputs={str(p.relative_to(D)):sha(p) for p in inputs})


def table(head, rows):
    def row(cells, tag):
        return '<tr>'+''.join(f'<{tag}>{escape(str(x))}</{tag}>' for x in cells)+'</tr>'
    return '<div><table><thead>'+row(head,'th')+'</thead><tbody>'+''.join(row(r,'td') for r in rows)+'</tbody></table></div>'


def report():
    verify()
    data = read(D/'scores.json')
    rep = read(D/'dispersion.json')
    assert list(data)==list(rep)==VAL
    videos = {key:clip(key,data[key],rep[key]) for key in VAL}
    (D/'clips/manifest.json').write_text(json.dumps(videos,indent=2)+'\n')
    dates={r['key']:r for r in read(D/'inputs/manifest.json')['rows']}
    attention=read(D/'attention/gpu-summary.json')
    paired=[r for c in attention['cases'].values() for r in c['rows'] if r['base'] and r['memory']]
    assert len(paired)==470 and all(r['base']['top']==r['memory']['top'] for r in paired)
    assert sum(r['memory']['exact']['offered'] for r in paired)==459
    assert sum(r['memory']['exact']['top'] for r in paired)==140
    assert all(not c['passed'] for d in data.values() for c in d['checks'].values())
    summary=[]
    for a in ARMS:
        scores=[v['wide'][a]['all'] for v in data.values()]
        summary.append([NAMES[a], *(f"{mean(v[reg]['mae'] for v in scores):.3f}" for reg in ('new','overlap','supported','missing')),
                        f"{mean(v['records'][a]['seconds'] for v in data.values()):.2f}"])
    def group(key):
        v=data[key]
        ref=dates[key.split('-')[0]]
        degrees=[v['flow'][a]['angles']['lk_apparent_total_deg'] for a in ARMS]
        miss=[v['wide'][a]['all']['missing'] for a in ARMS]
        reasons='、'.join(REASONS[t] for t,x in v['checks']['base-fill']['tests'].items() if x is not True)
        return [key,ref['day'],ref['anchor'],miss[0]['valid_frames'],' / '.join(f"{x['mae']:.2f}" for x in miss),
                ' / '.join(f'{x:.1f}' for x in degrees), reasons]
    random=[]
    for a in ('memory','fill'):
        random.append([NAMES[a],*(f"{mean(v[a]['means'][k] for v in rep.values()):.2f}" for k in
                     ('17_missing','43_missing','71_missing','spread','low','high'))])
    media=''.join(f'<figure><h3>{k}</h3><video controls muted playsinline preload="none" poster="clips/{k}.png" src="clips/{k}.mp4"></video>'
                  f'<figcaption>对照同刻参照和三个版本。{group(k)[-1]}未通过。<a href="clips/{k}.mp4">打开视频</a></figcaption></figure>' for k in VAL)
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>历史信息能补回转头细节吗</title><style>
body{{background:#f5f8fa;color:#193147;font:16px/1.8 system-ui;margin:auto;padding:4vw;max-width:1160px}}a{{color:#00675d}}h2{{margin-top:2em}}p{{max-width:960px}}
div{{overflow:auto}}table{{border-collapse:collapse;background:white;font-variant-numeric:tabular-nums;font-size:15px;width:100%}}th,td{{padding:9px 12px;border-bottom:1px solid #d7e1e7;text-align:left}}th{{background:#163a4d;color:white;white-space:nowrap}}td:nth-child(-n+2){{white-space:nowrap}}figure{{margin:2em 0}}video{{display:block;width:100%;aspect-ratio:1376/664;background:#102638}}figcaption{{color:#486172}}strong{{color:#953e10}}</style>
<small>V2　/　2026-12-09 生成　·　2026-12-13 离线复核　·　16 帧历史，61 帧输出</small>
<h1>历史信息能补回转头细节吗？</h1>
<p><strong>四条验证行程均未通过完整验收。保留线上版本。</strong> 逐帧筛选历史后，网络在共同查询的位置仍选了相同的候选。增加局部训练后，缺少支持区的平均色差小幅下降。重合区和几何稳定性没有同时改善。</p>
<p>本页只评价长摇镜。另见 <a href="../v2-horizon-review-20261213/README.md">8782 短版复核</a>。两项实验的权重路径、历史长度和时域有差异。</p>
<h2>01　先看哪些位置能核验</h2>
<p>使用 comma2k19 同一曝光的宽图作为参照。把前视裁剪外、宽图内的像素称为新区域。宽图之外不评分。转头后仍在前视裁剪内的部分称为重合区。历史支持来自模型深度和过去相机位置的估计，无法独立验证真实遮挡。支持区与缺少支持区之间还有未分类的过渡格。参照只能核查同刻旋转，不能证明未来或环绕正确。</p>
{table(['方法','新区域 ↓','重合区 ↓','有历史支持 ↓','缺少支持 ↓','离线秒/段'],summary)}
<p>每格误差为预测与参照的 RGB 平均绝对差，范围 0–255，越低越好。每帧先平均区域内的像素，再平均有数据的帧。四条行程等权。主种子 17。每案 448×256，10 帧/秒，首末相差 6 秒。排除当前帧后共 240 帧，缺少支持区可评分 203 帧。耗时为各案一次生成至保存的算术平均。不同批次负载不受控，不用于判断线上加速。</p>
{table(['片段','日期','原帧','有效帧','缺少支持区色差','表观转角（°）','局部训练对上轮的失败项'],[group(k) for k in VAL])}
<p>斜杠依次分隔上轮组合、筛选历史、增加局部训练。有效帧只计可核验且缺少支持的帧。用相邻帧角点跟踪估算表观转角，左负右正。目标为左右各 30°，允许偏差 3°。光流表示像素在相邻帧间的移动。双向跟踪共同有效的区域用于检查跨帧误差。门槛见 <a href="PLAN.md">预案</a> 和 <a href="SCORING.md">评分口径</a>。三个两两对照各通过 0/4。</p>
<h2>02　正确的历史位置在候选里吗？</h2>
<p>实拍地标共 19 个，只有 3 条行程找到对应点。同一地标会在多个帧格重复。筛选前读取 487/566 格，筛选后读取 470/566 格。两组共同读取的 470 格中，459 格的候选包含正确位置，140 格把它排在首位。共同读取的首选位置全部未变。140 次精确命中均来自 f1。按有地标的行程等权，首选精确命中率为 12.8%。p244 未测。注意力还会混合其余候选，首选命中不能等同于画质。</p>
<p><a href="evidence/index.html">实拍地标</a>　<a href="attention/gpu-summary.json">实际读取记录</a>　<a href="attention/rank.json">排序诊断</a>　<a href="motion/index.html">相机位移复核</a></p>
<p>12 条原始行程提供 720 对实际相机位姿，其中 711 对位移至少 1 米。扫描 12,960 个重叠窗口，左右均未找到符合 60° 环绕的路径。环绕精度未验证。</p>
<h2>03　换一份噪声，哪里变化最大？</h2>
{table(['方法','种子 17','种子 43','种子 71','波动','最低四分之一误差','最高四分之一误差'],random)}
<p>只看可核验且缺少支持的区域。种子列是各次色差。波动为同一像素三次生成值的总体标准差，再平均三个颜色通道。每帧按波动排序，比较两端四分之一像素的三次平均色差。单位均为色阶。波动大的位置误差也偏大，仅作诊断，无法当作出错概率。</p>
{media}
<h2>04　如何复算</h2>
<p>上轮组合关闭旧转头修正，并按新方向占比限制历史修正。下一组先筛选过去 15 帧的同表面证据。最后一组在四帧一组均无支持的新方向格加入可训练修正。其余权重冻结。6 条训练行程各取左右两个方向。训练 2 轮、24 步，每批 1 段。固定最后一步。优化器 AdamW，学习率 0.0001，可训练参数 123,728 个。损失为可核验目标格的第一步去噪速度均方误差。训练与验证按日期分开。旧模型接触史无法完全排除。</p>
<p>设备 NVIDIA GB10。<a href="training/environment.json">依赖和设备</a>　<a href="training/config.json">配置</a>　<a href="training/log.json">训练日志</a>　<a href="inputs/manifest.json">样本</a>　<a href="scores.json">逐帧分数</a>　<a href="dispersion.json">重复采样</a>　<a href="clips/manifest.json">视频校验</a></p>
<pre>bash V2/atlas_memory/run.sh train
bash V2/atlas_memory/run.sh validate</pre>
<p>上方列出历史训练和验证入口。只复核现有输出时，在仓库根目录执行下方两条命令。</p>
<pre>python3 -B -m V2.atlas_memory.score --check
python3 -B -m V2.atlas_memory.score --repeat --check</pre></html>"""
    (D/'report.html').write_text(html)


if __name__=='__main__':
    report()
