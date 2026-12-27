"""Read completed RGB and detector reports. Never used by the predictors.

python3 -B -m V4.trace.view <primary> [other arms] [--check] [--browser]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from V4.late_view import RIGHT
from V4.viewer import (ANCHOR, TRUTH, JOINT, ROOT, RUN as OLD, FROZEN, digest, png,
                       pixels, read, require, sha, write)

RUN = ROOT / 'runs/v4-trace-20261214'
OUT = RUN / 'viewer'
REGION = RUN.parent / 'v4-region-20261214/region'
TEMPLATE = Path(__file__).with_suffix('.tpl')
NAMES = dict(draft='历史投影草稿', wan='Wan 直接往返', zero='V4 关控制',
             region='V4 分区域', anchor='V3 原版', truth='未来实拍')
TITLES = dict(adaptive='自适应保护', object='只保护车辆', guided='车辆与背景引导',
              preserve='加强草稿保留', balance='平衡修正', detail='细节修正', project='几何投影')
ACCENT, MUTED, INK = '#8bead0', '#b1c5d4', '#f4f8fe'


def report(arm):
    folder = {'anchor': OLD/'anchor', 'region': REGION, 'zero': OLD/'zero'}.get(arm, RUN/arm)
    full = folder/'score47.json'
    stages = folder/'stages.json'
    path = stages if stages.is_file() else full
    raw = read(path)
    rows = {v['key']: v for v in raw['windows']}
    require(set(RIGHT).issubset(rows) and len(rows) == len(raw['windows']), f'incomplete {arm}')
    if full.is_file():
        raw47 = raw if path == full else read(full)
        require(raw47['arm'] == arm and raw47['noncausal'] is False and len(raw47['windows']) == 47
                and raw47['groups']['large_right']['keys'] == RIGHT, f'different cohort {arm}')
        if path == stages:
            for w in raw47['windows']:
                if w['key'] in RIGHT:
                    require(all(w[f] == rows[w['key']][f] for f in ('rgb_sha256', 'vehicle', 'predictions')),
                            'changed full scoring inputs')
    require(raw.get('arm', arm) == arm, f'wrong stage {arm}')
    return rows, path, raw


def overlap(a, b):
    x, y, right, bottom = a
    x2, y2, r2, b2 = b
    inter = max(0, min(right, r2)-max(x, x2)) * max(0, min(bottom, b2)-max(y, y2))
    return inter / ((right-x)*(bottom-y)+(r2-x2)*(b2-y2)-inter)


def detections(row, real, clip, target):
    frames = []
    for i, (boxes, measurement, refs) in enumerate(zip(row['predictions'], row['vehicle'], real, strict=True)):
        predicted = [b['xyxy'] for b in boxes]
        pairs = measurement['pairs']
        mapping = [None] * len(refs)
        used = set()
        for p in pairs:
            q, j = p['pred_index'], p['real_index']
            require(0 <= q < len(predicted) and 0 <= j < len(refs) and q not in used and mapping[j] is None, 'reused pair')
            score = overlap(predicted[q], refs[j])
            require(score >= .5 and abs(score-p['overlap']) < 1e-5, 'overlap changed')
            mapping[j] = q
            used.add(q)
        require((len(refs), len(predicted), len(used)) ==
                (measurement['real'], measurement['predicted'], measurement['matched']), 'count changed')
        mae = float(np.abs(clip[i+1].astype(np.int16)-target[i+1]).mean())
        if 'images' in row:
            require(abs(row['images']['frames'][i]['mae']-mae) < 1e-6, 'wrong time')
        # Keep a poorly localized box distinct from an entirely blank detector output.
        overlaps = [overlap(predicted[q], b) if q is not None
                    else max((overlap(p, b) for p in predicted), default=None)
                    for b, q in zip(refs, mapping, strict=True)]
        frames.append(dict(boxes=predicted, mapping=mapping, iou=overlaps, mae=mae))
    return frames


def source(arm, key):
    if arm == 'truth':
        return JOINT/'truth'/f'{key}.npy'
    if arm == 'draft':
        return ANCHOR/key/'draft.npy'
    folder = {'anchor': ANCHOR, 'region': REGION, 'zero': OLD/'zero'}.get(arm, RUN/arm)
    return folder/key/'rgb.npy'


def picture(key, arm, frame):
    return OUT/'frames'/f'{key}-{arm}-{frame}.png'


def case(k, ref, labels, reports, check):
    """Pair the same eight target frames only. Copy lossless PNGs for offline viewing."""
    target = pixels(source('truth', k))
    ids = ref['raw_frame_indices']
    ms = 1000*(np.asarray(ref['timestamps_s'])-ref['timestamps_s'][0])
    require(ids == [ref['cutoff']+2*i for i in range(9)] and abs(ms-np.arange(9)*100).max() < 25,
            f'frame pairing {k}')
    base = reports['region'][k]
    require(digest(target) == ref['truth_sha256'] == labels['digest'] == base['truth_sha256'] and
            digest(target[0]) == base['input_sha256'] and ref['route'] == labels['route'] == base['route']
            and ref['cutoff'] == base['cutoff'], f'wrong real frames {k}')
    real = [[b['xyxy'] for b in x] for x in labels['frames']]
    require(len(real) == 8, 'expected eight future frames')
    for j in range(1, 9):
        png(picture(k, 'truth', j), target[j], check)
    region = read(REGION/k/'result.json')
    require(region['history'][-1] == ids[0] and region['steps'] == 4 and region['seed'] == 17
            and region['trace']['source_sha256'] == region['trace']['shared']['source_initial_sha'], 'wrong condition')
    probe = read(RUN/'wan'/k/'probe.json')
    require(probe['key'] == k and probe['driver'] == region['history'] and
            probe['source'] == region['trace']['source_sha256'] and probe['region'] == base['rgb_sha256']
            and probe['draft'] == region['draft_sha256'] and probe['sha'] == reports['wan'][k]['rgb_sha256'],
            'different source or decoder probe')
    arms, controls = {}, {}
    for arm, rows in reports.items():
        row = rows[k]
        path = source(arm, k)
        clip = pixels(path)
        require(row['rgb_sha256'] == digest(clip), f'{k} {arm} RGB changed')
        for name in ('cutoff', 'request_deg', 'input_sha256', 'route', 'truth_sha256'):
            if name in row:
                require(row[name] == base[name], f'{k} {arm} {name} changed')
        if arm == 'draft':
            require(region['draft_sha256'] == digest(clip) and np.array_equal(clip[0], target[0]),
                    f'{k} draft differs')
        if 'result_sha256' in row:
            require(sha(path.parent/'result.json') == row['result_sha256'], 'different result metadata')
        if arm not in NAMES and (path.parent/'result.json').exists():
            metadata = read(path.parent/'result.json')
            require(metadata['noncausal'] is False and metadata['key'] == k and metadata['arm'] == arm
                    and metadata['rgb_sha256'] == digest(clip) and
                    all(metadata[n] == region[n] for n in ('seed','cutoff','steps','input_sha256','draft_sha256'))
                    and all(metadata['trace'][n] == region['trace'][n] for n in
                            ('source_sha256', 'camera_hashes', 'noise_sha256', 'target_c2w_m')),
                    'unpaired candidate inputs')
            ctrl = metadata['trace']['control']
            if arm == 'adaptive':
                require(ctrl['route'] == ('detail' if ctrl['corners'] < 70 else 'balance')
                        and 0 <= ctrl['gain'] <= 1 and ctrl['base_latent'] == region['trace']['latent_sha256'],
                        'incorrect texture policy or input')
            controls[arm] = {v:ctrl[v] for v in ('corners', 'gain', 'route') if v in ctrl}
        if (path.parent/'check.json').exists():
            run = read(path.parent/'check.json')
            state = probe['state_sha']
            if arm.startswith('dev_'):
                extra = read(RUN/'aux'/k/'state.json')
                require(extra['key'] == k and extra['region'] == probe['region'] and
                        extra['input'] == base['input_sha256'], 'unpaired diagnostic')
                state = extra['sha256']
            require(run.get('mode', arm) == arm and run['key'] == k and run['rgb'] == digest(clip)
                    and run['state'] == state, 'different prediction probe')
        for j in range(1, 9):
            png(picture(k, arm, j), clip[j], check)
        arms[arm] = detections(row, real, clip, target)
    return dict(route=ref['route'], cut=ids[0], targets=ids[1:], ms=ms[1:].round(3).tolist(),
                request=base['request_deg'], real=real, arms=arms, controls=controls)


def collect(arms, check):
    require(arms and len(set(arms)) == len(arms)
            and all(s not in NAMES and re.fullmatch('[a-zA-Z0-9_-]+', s) for s in arms), 'invalid trial name')
    require(sha(JOINT/'score.json') == FROZEN[JOINT/'score.json'], 'changed joint replay')
    refs = {r['key']: r for r in read(JOINT/'score.json')['curves']['windows']}
    labels = read(TRUTH)['windows']
    reports, evidence = {}, {}
    for name in ('anchor', 'draft', 'wan', 'zero', 'region', *arms):
        reports[name], file, raw = report(name)
        if name == 'anchor':
            detector = raw['detector']
            require(sha(TRUTH) == raw['sources'][str(TRUTH.relative_to(ROOT))], 'truth labels changed')
        elif 'detector' in raw:
            require(raw['detector'] == detector, 'different detector configuration')
        evidence[name] = dict(file=str(file.relative_to(RUN.parent)), sha=sha(file))
    cases = {k: case(k, refs[k], labels[k], reports, check) for k in RIGHT}
    require(len({w['route'] for w in cases.values()}) == 4, 'trip count changed')
    counts = [sum(len(w['real'][t]) for w in cases.values()) for t in range(8)]
    require((sum(counts), sum(counts[4:]), counts[7]) == (115, 60, 14), 'truth count drift')
    return dict(arms=arms, names={**NAMES, **{a:TITLES.get(a, a) for a in arms}}, cases=cases,
                evidence=evidence, labels=sha(TRUTH), records=sha(JOINT/'score.json'))


def sheet(d):
    """An unobstructed crop of every right turn for report readers."""
    main = d['arms'][0]
    columns = ('draft', 'wan', 'region', 'anchor', main, 'truth')
    image = Image.new('RGB', (2200, 1385), '#0c1a26')
    write(image, 28, 45, 'V4   /   大右转时，车辆在哪里失配？', 34, INK, bold=True)
    write(image, 2172, 45, '末帧 +0.8 秒    ·    同一窗口的各列使用相同裁剪    ·    2 倍放大', 23, ACCENT, right=True)
    for i, arm in enumerate(columns):
        title = d['names'][arm]
        write(image, 28+360*i, 110, title, min(23, 315//len(title)), ACCENT if arm == main else INK, bold=True)
    for j, k in enumerate(RIGHT):
        w = d['cases'][k]
        y = 148+223*j
        x0 = (268, 58, 67, 268, 268)[j]
        write(image, 28, y+10, f"{k}    /    原帧 {w['cut']} → {w['targets'][-1]}    ·    请求右转 {w['request'][-1]:.2f}°", 20, INK)
        write(image, 2172, y+10, f'横向 {x0} 至 {x0+175} 像素    ·    纵向 82 至 155 像素', 18, right=True)
        n = len(w['real'][-1])
        for i, arm in enumerate(columns):
            x = 28+360*i
            with Image.open(picture(k, arm, 8)) as shot:
                crop = shot.crop((x0, 82, x0+176, 156)).resize((352, 148), Image.Resampling.NEAREST)
                image.paste(crop, (x, y+30))
            text = f'实拍检出 {n} 框'
            if arm != 'truth':
                a = w['arms'][arm][-1]
                m = sum(i is not None for i in a['mapping'])
                text = (f'整帧匹配 {m} / {n}' if n else '实拍无框') + f"    ·    检出 {len(a['boxes'])} 框"
            write(image, x, y+196, text, 18, ACCENT if arm == main else MUTED)
    write(image, 28, 1300, '看第一行右侧车辆与第二行夜间白车的位置和形状。匹配数按整帧计算。失配也可能来自位置偏移或检测器漏检。', 23, INK)
    write(image, 28, 1344, '来源    comma2k19 开发录像    ·    5 窗、4 趟行程    ·    448 × 256 像素    ·    YOLOv5s 分数 ≥ 0.35，交并比 ≥ 0.50    ·    Wan 直接往返跳过 FlashRender。', 20)
    return image


def build(arms, check):
    require(not any(p.is_symlink() for p in (OUT, OUT/'frames', OUT/'index.html')), 'linked output')
    if not check:
        (OUT/'frames').mkdir(parents=True, exist_ok=True)
    d = collect(arms, check)
    png(OUT/'comparison.png', np.asarray(sheet(d)), check)
    packet = json.dumps(d, separators=(',', ':'), ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    template = TEMPLATE.read_text()
    require(template.count('@@DATA@@') == 1, 'bad page template')
    page = template.replace('@@DATA@@', packet)
    path = OUT/'index.html'
    if check:
        require(path.read_text() == page, 'viewer has changed')
    else:
        path.write_text(page)
    print(path, sha(path), '5 × 8 times', arms)


def browser_check():
    from playwright.sync_api import sync_playwright

    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=['--disable-gpu'])
        page = browser.new_page(viewport={'width': 1450, 'height': 1000})
        page.set_default_timeout(10000)
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('request', lambda r: errors.append(r.url) if not r.url.startswith('file:') else None)
        page.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
        page.goto((OUT/'index.html').as_uri())
        ready = '#shots[data-ready=yes]'
        page.wait_for_selector(ready)
        require(page.locator('article').count() == 6, 'panel count')
        page.locator('#object button').first.click()
        require(page.evaluate('z===4 && show'), 'individual focus')
        page.click('#overlay')
        page.keyboard.press('Escape')
        page.locator('#trend g').nth(4).click()
        page.wait_for_selector(ready)
        require(page.evaluate("t===4 && $('trendkey').textContent.includes('+0.5 秒')"), 'trend mismatch')
        page.locator('canvas').first.click()
        require(page.evaluate('z===2 && !show'), 'manual zoom')
        page.keyboard.press('ArrowLeft')
        page.wait_for_selector(ready)
        require(page.evaluate('t===3'), 'arrow key')
        page.click('#play')
        page.wait_for_timeout(670)
        page.click('#play')
        page.wait_for_selector(ready)
        require(page.evaluate('t!==3 && timer===null'), 'playback')
        page.click('#overlay')
        page.keyboard.press('Escape')
        count = page.evaluate("""async ()=>{
          const wait=async()=>{
            for(let i=0;i<300 && $('shots').dataset.ready==='no';i++)await new Promise(r=>setTimeout(r,4));
            const c=actions();
            if($('shots').dataset.ready!=='yes' || !$('stamp').textContent.includes('目标原帧 '+c.targets[t]) ||
               $('clock').textContent!==stamp(t)+' 秒' ||
               !pending.every((img,i)=>img.src.endsWith('/'+key+'-'+cols()[i]+'-'+(t+1)+'.png') &&
                   panels[i].p.dataset.name===cols()[i]) ||
               $('object').querySelectorAll('button').length!==c.real[t].length)
                throw Error('page pairing '+key+' '+t);
          };
          let n=0;
          for(const a of data.arms){
            $('trial').value=a;$('trial').dispatchEvent(new Event('change'));await wait();
            for(const b of $('windows').children){
              b.click();await wait();
              for(let i=0;i<8;i++){
                $('rail').children[i].click();await wait();n++;
              }
            }
          }
          $('base').value='zero';$('base').dispatchEvent(new Event('change'));await wait();
          $('summary').querySelector('button').click();await wait();
          if(t!==0 || cols()[2]!=='zero')throw Error('summary or baseline');
          return n;
        }""")
        require(count == page.locator('#trial option').count()*40, 'skipped frame')
        for width in (360, 480, 600, 710, 900, 930, 1200, 1450, 1910):
            page.set_viewport_size(dict(width=width, height=935))
            require(page.evaluate('document.documentElement.scrollWidth<=innerWidth+1'), f'wide page {width}')
        browser.close()
    require(not errors, errors)
    print(f'Chromium {count} paired times across candidates, six displays, two baselines, '
          'zoom, detections, playback, nine widths. No external requests.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arms', nargs='*')
    p.add_argument('--check', action='store_true')
    p.add_argument('--browser', action='store_true')
    args = p.parse_args()
    if args.check and not args.arms:
        packet = (OUT/'index.html').read_text().split('<script id="payload" type="application/json">')[1].split('</script>')[0]
        args.arms = json.loads(packet)['arms']
    build(args.arms, args.check)
    if args.browser:
        browser_check()
