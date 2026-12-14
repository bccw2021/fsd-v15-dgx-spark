"""Offline viewer. Only consumes sealed evidence after generation and scoring."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import mean

import numpy as np

from V3.evaluate import JOINT, ROOT, pixels, read, require, sha
from V3.viewer import digest, png
from .paths import RUN, BASE, ARMS

DISPLAY = ('sensor', *ARMS) + (('guard',) if (RUN/'guard/metrics.json').exists() else ())
VEHICLES = RUN/'vehicles'
WIDE = ROOT/'runs/v2-camera-wide-20261213/wide'
ARCHIVE = ROOT/'runs/v3-flashrender-20261213/replay/scores.json'


def grouped(rows, field):
    d = defaultdict(list)
    for w in rows:
        x = field(w)
        if x is not None:
            d[w['route']].append(x)
    return mean(mean(values) for values in d.values()) if d else None


def summarize(master, cars, arms):
    tables = {}
    models = ('aligned', *arms)
    windows = {r['key']:r for r in master['windows']}
    common = {k for k,w in windows.items() if all(w['stats'][a] is not None for a in ('real',*models))}
    for name, cg in cars['sensor']['groups'].items():
        keys = sorted(cg['keys'], key=lambda k: (-abs(windows[k]['request_deg'][-1]),k))
        rows = [windows[k] for k in keys]
        frames = [f for w in rows for f in w['outside']['frames'] if f['pixels']]
        valid = [w for w in rows if w['key'] in common]
        records = {}
        for arm in models:
            lost = [w['key'] for w in rows if w['stats'][arm] is None or w['stats']['real'] is None]
            counts = {}
            if arm in cars:
                car = cars[arm]['groups'][name]
                require(set(keys)==set(car['keys']), 'different vehicle windows')
                m, p = car['route_mean'], car['pooled']
                counts = dict(vehicle=m['mae']['mean'], recall=m['recall']['mean'],
                              vehicleRoutes=m['recall']['routes'], withVehicle=car['with_real_windows'],
                              matched=p['matched'], count=p['real'], extra=p['extra'])
            area = sum(f['pixels'] for f in frames)
            pooled = sum(f['pixels']*f['metrics'][arm]['mae'] for f in frames)/area if area else None
            m = dict(**counts, lost=lost, pooled=pooled,
                turn=grouped(valid,lambda w:w['stats'][arm]['tracking_mae_deg']),
                available=grouped([w for w in rows if w['stats'][arm] is not None and w['stats']['real'] is not None],lambda w:w['stats'][arm]['tracking_mae_deg']),
                border=grouped(rows, lambda w:w['outside']['mean'][arm]['mae'] if w['outside']['mean'] else None),
                **{key:grouped(rows,lambda w:w['images'][arm]['mean'][key])
                   for key in ('lpips','ssim','psnr_db')})
            if name in ('all','curves','original'):
                ref = master if name=='all' else master['groups'][name]
                require(set(keys)==set(ref['keys']) and len(lost)+ref['motion']['individual'][arm]['valid_windows']==len(keys),
                        f'{name} coverage mismatch')
                require(abs(m['lpips']-ref['route_mean']['images'][arm]['lpips'])<1e-7, 'LPIPS mismatch')
                if frames:
                    require(abs(m['border']-ref['outside']['route_mean'][arm]['mae'])<1e-6,'boundary mismatch')
            records[arm]=m
        tables[name]=dict(keys=keys, routes=len({w['route'] for w in rows}), common=len(valid),
            commonRoutes=len({w['route'] for w in valid}), outsideFrames=len(frames),
            pixels=sum(f['pixels'] for f in frames), records=records)
    return tables


def export(root, key, archive, score, indices, boxes, results, check, arms):
    w = indices[arms[-1]][key]
    truth = pixels(JOINT/'truth'/f'{key}.npy')
    require(digest(truth)==w['truth_sha256']==archive['truth_sha256'] and
            digest(truth[0])==w['input_sha256']==archive['input_sha256'], f'{key} wrong observation')
    cutoff = w['cutoff']
    ids = archive['raw_frame_indices']
    require(ids==list(range(cutoff,cutoff+17,2)), f'{key} invalid clock')
    times = np.array(archive['timestamps_s'])
    require(np.max(abs(times-times[0]-np.arange(9)*.1))<=.025, f'{key} unusual time')
    out = root/'frames'/key
    require(not out.is_symlink(), 'unsafe frames folder')
    if not check:
        out.mkdir(exist_ok=True)
    data = {}
    for arm in ('truth',*arms):
        evidence = boxes[arm]['windows'][key]
        require(evidence['route']==w['route']==archive['route'] and len(evidence['frames'])==8, 'unpaired detections')
        item = dict(boxes=[[b['xyxy'] for b in frame] for frame in evidence['frames']])
        if arm=='truth':
            clip = truth
            item['angle'] = w['flow']['real']['angles_deg']
        else:
            folder = (BASE if arm=='sensor' else RUN)/arm/key
            individual = indices[arm][key]
            require(all(w[k]==individual[k] for k in ('route','input_sha256','truth_sha256','cutoff','request_deg')),
                    f'{key} unpaired {arm}')
            require(sha(folder/'rgb.npy')==score[arm]['files_sha256'][key]['rgb.npy'],f'{key} {arm} RGB drift')
            clip = pixels(folder/'rgb.npy')
            require(digest(clip)==individual['rgb_sha256'] and w['images'][arm]==individual['images'][arm],
                    f'{key} {arm} score drift')
            v = results[arm][key]
            require(v['route']==w['route'] and len(v['frames'])==8, 'vehicle scope mismatch')
            item.update(angle=w['flow'][arm]['angles_deg'], seconds=w['seconds'][arm],
                        metrics=w['images'][arm]['frames'], vehicles=[])
            for i, frame in enumerate(v['frames']):
                require(frame['t']==i+1 and frame['predicted']==len(item['boxes'][i]) and
                        frame['real']==len(data['truth']['boxes'][i]), f'{key} {arm} box count')
                err = abs(truth[i+1].astype(np.int16)-clip[i+1]).mean()
                require(abs(err-item['metrics'][i]['mae'])<1e-6,f'{key} {arm} frame drift')
                outside = w['outside']['frames'][i]
                item['vehicles'].append(dict(matched=frame['matched'], real=frame['real'],
                    correct=[p['pred_index'] for p in frame['pairs']],
                    manual=frame.get('right_vehicle'),
                    boundary=outside['metrics'][arm]['mae'] if outside['pixels'] else None,
                    mae=frame['sum_absolute_rgb']/frame['real_pixels']/3 if frame['real_pixels'] else None))
        require(evidence['digest']==digest(clip), f'{key} {arm} detections from a different clip')
        for i,f in enumerate(clip[1:],1):
            png(out/f'{arm}-{i}.png',f,check)
        data[arm] = item
    bank = []
    if 'track' in arms:
        draft_path = RUN/'track'/key/'draft.npy'
        require(sha(draft_path)==score['track']['files_sha256'][key]['draft.npy'],'draft changed')
        for i,draft in enumerate(pixels(draft_path)[1:],1):
            png(out/f'draft-{i}.png',draft,check)
    if 'long' in arms:
        h = RUN/'history'/f'{key}.npz'
        source = RUN/'long'/key/'source_ids.npy'
        require(sha(h)==w['bank']['sha256'] and sha(source)==score['long']['files_sha256'][key]['source_ids.npy'],
                'memory evidence changed')
        hits = np.load(source,allow_pickle=False)
        with np.load(h,allow_pickle=False) as pack:
            require(np.all(pack['times']<pack['cutoff_s']) and int(pack['anchor'])==cutoff,'history leakage')
            for j,(raw,ix,when) in enumerate(zip(pack['rgb'],pack['ids'],pack['times'],strict=True)):
                counts = (hits==j).sum((1,2)).tolist()
                require(sum(counts)==w['bank']['hits'][j], 'memory hits differ')
                png(out/f'past-{j}.png',raw,check)
                bank.append(dict(id=int(ix), age=float(pack['cutoff_s']-when), counts=counts))
        require([sum(r['counts'][i] for r in bank) for i in range(8)]==w['bank']['frame_hits'], 'memory time mismatch')
    gate = None
    if 'guard' in arms:
        folder = RUN/'guard'/key
        trace = read(folder/'result.json')['trace']
        require(trace['gate_applied']==w['gate_applied'], 'guard activations changed')
        if w['gate_applied']:
            source = pixels(folder/'condition.npy')
            alpha = np.load(folder/'alpha.npy',allow_pickle=False)
            require(digest(source)==trace['condition_rgb_sha'] and abs(alpha.mean()-trace['mean_gate'])<1e-5,
                    'changed compressed source')
            for i,img in enumerate(source[1:],1):
                png(out/f'condition-{i}.png',img,check)
            gate = [float(np.mean(x)) for x in alpha]
            require(len(gate)==2 and all(0<=a<=.97 for a in gate),'invalid gate')
        else:
            require(indices['focus'][key]['rgb_sha256']==w['rgb_sha256'],'guard changed small turn')
    with np.load(WIDE/f'{key}.npz',allow_pickle=False) as old:
        wide = old['rgb'][-1]
        require(int(old['ids'][-1])==cutoff and np.array_equal(wide[:,192:640],truth[0]),'wrong wide frame')
    png(out/'cutoff.png',wide,check)
    moves = w.get('tracking_input',{}).get('proposals',[])
    return dict(route=w['route'], cutoff=cutoff, target=ids[1:], speed=w['speed_mps'], dt=(times[1:]-times[0]).tolist(),
                request=w['request_deg'], recorded=archive['recorded']['yaw_right_deg'], data=data, bank=bank,
                moved=[sum(r['pixels'][i] for r in moves) for i in range(8)],
                proposals=len(moves), gate=gate, gaps=[f['void_pixels'] for f in indices['sensor'][key]['outside']['frames']])


def build(root=RUN,check=False,arms=DISPLAY):
    # Local partial previews must be created outside the experiment and carry a visible label.
    root = Path(root)
    require(arms==DISPLAY or root.resolve()!=RUN.resolve(),'cannot publish partial evidence')
    output = root/'report.html'
    folder = root/'frames'
    require(not output.is_symlink() and not folder.is_symlink(),'unsafe report destination')
    if not check:
        folder.mkdir(exist_ok=True,parents=True)
    prior = {w['key']:w for w in read(ARCHIVE)['windows']}
    score, indices, boxes, cars, results = {},{},{},{},{}
    for arm in ('truth', *arms):
        path = VEHICLES/f'{arm}-boxes.json'
        b = boxes[arm] = read(path)
        require(b['side']==arm and b['model']==boxes['truth']['model'] and b['windows'].keys()==prior.keys(),
                f'{arm} detection evidence mismatch')
        if arm=='truth':
            continue
        v = cars[arm] = read(VEHICLES/f'{arm}-scores.json')
        require(v['pred_boxes_sha']==sha(path) and v['reference_boxes_sha']==sha(VEHICLES/'truth-boxes.json'),
                f'{arm} changed vehicle boxes')
        s = score[arm] = read((BASE if arm=='sensor' else RUN)/arm/'metrics.json')
        results[arm] = {w['key']:w for w in v['windows']}
        indices[arm] = {w['key']:w for w in s['windows']}
        require(s['arm']==v['arm']==arm and s['driver_matches_V3']==47 and
                indices[arm].keys()==prior.keys()==results[arm].keys() and len(prior)==47, 'wrong scope')
    master = score[arms[-1]]
    tables = summarize(master,cars,arms)
    for name, scope in tables.items():
        rows = [prior[k] for k in scope['keys']]
        scope['driver']=grouped(rows,lambda w:mean(w['driving']['V3']['camera_yaw_errors_deg']))
        scope['driverLast']=grouped(rows,lambda w:w['driving']['V3']['camera_yaw_errors_deg'][-1])
    if 'guard' in arms and (RUN/'summary.json').is_file():
        summary = read(RUN/'summary.json')
        for name,group in tables.items():
            measured = summary['groups'][name]
            require(group['common']==measured['matched'] and
                    abs(group['driver']-measured['driver_yaw'])<1e-7,'summary scope drift')
            for arm,rec in group['records'].items():
                for local,field in [('lpips','lpips'),('ssim','ssim'),('turn','angle'),
                                    ('border','outside'),('pooled','pooled_outside'),
                                    ('vehicle','car_mae'),('recall','car_recall')]:
                    u,v = rec.get(local),measured['arms'][arm].get(field)
                    require((u is None and v is None) or
                            (u is not None and v is not None and abs(u-v)<1e-6),
                            f'{name}/{arm} {field} differs from independent report')
    timings = {}
    for a in ('aligned',*arms):
        times = master['latency_s'][a]
        timings[a] = dict(median=times['median'], p95=times['p95'], timely=times['within_horizon'],
                           stages={k:v['median'] for k,v in master['stages_s'][a].items()})
    checks = {a:score[a]['groups']['curves']['comparisons']['sensor']['checks'] for a in arms[1:]}
    paired = {a:score[a]['groups']['curves']['comparisons']['sensor']['route_mean'] for a in arms[1:]}
    def job(key):
        return key,export(root,key,prior[key],score,indices,boxes,results,check,arms)
    with ThreadPoolExecutor(max_workers=3) as pool:
        cases = dict(pool.map(job,sorted(prior)))
    if 'guard' in arms:
        checks['guard_vs_focus']=score['guard']['groups']['curves']['comparisons']['focus']['checks']
    content = dict(arms=arms,cases=cases,tables=tables,timings=timings,checks=checks,paired=paired,preview=arms!=DISPLAY)
    payload = json.dumps(content,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    html = HTML.replace('@@DATA@@',payload)
    if check:
        require(output.read_text(encoding='utf-8')==html, 'report mismatch')
    else:
        tmp=output.with_suffix('.tmp')
        tmp.write_text(html,encoding='utf-8')
        tmp.replace(output)
    print(output,len(cases),'windows,',len(list(folder.glob('*/*.png'))),'PNG images,',sha(output))


def browser_test(folder=RUN):
    """Read-only Chromium check. Requires the host's existing Playwright installation."""
    from playwright.sync_api import sync_playwright
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(args=['--disable-gpu'])
        tab=browser.new_page(viewport=dict(width=1360,height=808))
        tab.on('pageerror',lambda e:errors.append(str(e)))
        tab.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        tab.set_default_timeout(5000)
        tab.goto((folder/'report.html').as_uri())
        def ready():
            tab.wait_for_selector('#status[data-state=ready]')
        ready()
        require(tab.locator('#case').input_value()=='curve-01','default case')
        columns=tab.locator('#tiles .tile').count()
        for width,height in ((375,780),(900,675),(1280,790),(1720,980)):
            tab.set_viewport_size(dict(width=width,height=height))
            require(tab.evaluate('document.body.scrollWidth<=innerWidth'), 'viewport overflow')
            require(tab.evaluate('[...document.querySelectorAll(".nums,.title")].every(e=>e.scrollWidth<=e.offsetWidth+1)'),
                    f'clipped tile at {width}')
        for c in range(1,9):
            tab.locator('#slider').fill(str(c))
            ready()
            require(tab.locator('#time').inner_text()==f'+0.{c} 秒' and
                    str(390+2*c) in tab.locator('#place').inner_text(),'slider time')
        tab.locator('#boxes').check()
        require('绿框' in tab.locator('#caption').inner_text(),'detector overlay')
        tab.locator('#full-truth').click(position={'x':45,'y':70})
        require('已固定' in tab.locator('#caption').inner_text(),'ROI')
        tab.locator('#reset').click()
        require('已固定' not in tab.locator('#caption').inner_text(),'ROI reset')
        for mode in tab.locator('#versions button').all():
            mode.click()
            ready()
            expected=columns if mode.get_attribute('data-mode')=='all' else 3
            require(tab.locator('#tiles .tile').count()==expected,'step comparison')
        tab.locator('[data-mode=all]').click()
        ready()
        tab.locator('#play').click()
        tab.wait_for_function("document.getElementById('slider').value!='8'")
        tab.locator('#play').click()
        ready()
        for g in ('large_right','curves','original','right','all'):
            tab.select_option('#statsGroup',g)
            require(tab.locator('#scores tbody tr').count()==columns,'missing results')
            tab.select_option('#group',g)
            ready()
        keys=tab.locator('#case option').evaluate_all('opts=>opts.map(o=>o.value)')
        require(len(keys)==47,'missing test windows')
        for k in keys:
            tab.select_option('#case',k)
            ready()
            require(tab.locator('#case').input_value()==k,'case change')
            tab.wait_for_function('Array.from(document.querySelectorAll("#evidence img")).every(im=>im.complete&&im.naturalWidth)')
        require(not errors,repr(errors))
        print('Chromium: 47 windows, 8 target times, 5 subsets, 4 sizes, all comparisons, zoom, overlays, playback verified.')
        browser.close()


HTML = r'''<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>转弯时的车辆与路面 · V3 三秒视觉记忆</title>
<style>
:root{--ink:#142e3e;--muted:#516776;--line:#d6e0e5;--teal:#007468;--mint:#e5f4ee;--sand:#fff2e4;--warn:#93411b;--page:#f1f5f7}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--page);font:14px/1.55 "Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main,.top{max-width:1720px;width:96%;margin:auto}
header{background:#102c3b;color:white}
.top,.row,.spread,.bar,.stack{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.top,.spread{justify-content:space-between}
.top{min-height:71px;padding:11px 0}
.mark{display:grid;place-items:center;color:#86eed5}
.top h1{font-size:22px;letter-spacing:.03em;margin:0;font-weight:650}
.top .subtitle{color:#a7c5d1;font-size:12px;letter-spacing:.09em}
nav{display:flex;gap:20px}
a{color:var(--teal);text-underline-offset:4px}
nav a{color:#d6e9ee;text-decoration:none;font-size:13px}
nav a:hover{text-decoration:underline}
section,.panel{border:1px solid var(--line);border-radius:13px;background:white;margin:14px 0;padding:19px 22px;scroll-margin-top:12px}
section h2{font-size:18px;line-height:1.4;margin:0;font-weight:670}
h3{font-size:16px;margin:0}
p{margin:5px 0}
small,.note,.sub{font-size:12px;color:var(--muted)}
.note{font-size:13px;line-height:1.7}
#scene{padding:0;background:none;border:0}
#headline{background:#e4f3ef;border-left:4px solid var(--teal);padding:10px 14px;margin:0 0 14px;border-radius:3px 8px 8px 3px;font-size:14px}
#headline.bad{background:#fff2e3;border-color:#d97735;color:#71371c}
#headline a{font-size:13px}
#pipeline{display:grid;grid-template-columns:repeat(var(--num),minmax(0,1fr));gap:10px;margin:9px 0}
#pipeline figure{margin:0}
#pipeline figcaption{font-size:13px;font-weight:600;margin-bottom:5px}
#pipeline img{display:block;width:100%;border-radius:5px}
@media(max-width:880px){#pipeline{grid-template-columns:repeat(2,minmax(0,1fr))}}
.controls{gap:10px}
button,select{font:inherit;font-weight:530;cursor:pointer;color:var(--ink);background:white;border:1px solid #cbd7dc;border-radius:7px;height:36px;padding:0 12px}
button:hover,select:hover{border-color:var(--teal);color:var(--teal)}
button:focus-visible,a:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #0bbdb2;outline-offset:2px}
button.active,button[aria-pressed=true],button.action{background:var(--teal);border-color:var(--teal);color:white}
button:disabled{opacity:.45;cursor:default}
button.icon{min-width:32px;padding:0 10px;font-size:19px;font-family:sans-serif}
select{padding:0 9px;max-width:100%;min-width:0}
#case{width:190px}
.pair{display:flex;align-items:center;gap:5px}
#versions{display:flex;flex-wrap:wrap;gap:4px}
#versions button{font-size:13px;padding:0 11px}
label{display:inline-flex;align-items:center;gap:6px;white-space:nowrap;cursor:pointer}
input{accent-color:var(--teal)}
input[type=checkbox]{width:16px;height:16px;margin:0}
#clock{margin:13px 0 10px;gap:7px}
#clock b{font-size:16px}
#place{color:var(--muted);font-size:13px}
#armTip{font-size:13px}
#tiles{display:grid;grid-template-columns:repeat(var(--columns),minmax(0,1fr));gap:10px}
.tile{border:1px solid var(--line);border-radius:10px;background:white;overflow:hidden;min-width:0}
.tile .title{display:flex;gap:7px;align-items:center;padding:8px 10px;font-size:14px;font-weight:680}
.tile .title small{margin-left:auto;font-weight:500}
.dot{display:inline-block;width:9px;height:9px;border-radius:3px;background:var(--color);flex-shrink:0}
.img{position:relative;background:#122937;line-height:0;overflow:hidden}
.img canvas{display:block;width:100%;height:auto}
[data-view]{cursor:crosshair}
canvas.zoom{image-rendering:pixelated}
.lens{position:absolute;bottom:4px;right:5px;padding:3px 5px;background:#102c3bd6;color:#f8ffff;border-radius:3px;font-size:10px;line-height:1.35;pointer-events:none}
.detail{border-top:3px solid white}
.nums{padding:8px 10px;font-size:12px;font-weight:500}
.nums>div{display:flex;justify-content:space-between;gap:4px}
.nums span{color:var(--muted)}
.nums b{font-size:13px;font-weight:600}
.nums .strong{font-size:13px;border-bottom:1px solid #e4ebef;padding-bottom:4px;margin-bottom:5px}
.no{color:#a13d17}.ok{color:#00685f}
#status{font-size:12px}
#status[data-state=error]{color:#b13c17;font-weight:600}
#caption{margin:8px 0}
#transport{border-radius:10px;border:1px solid var(--line);padding:11px 15px;background:white;display:flex;align-items:center;gap:13px;flex-wrap:wrap}
#transport .axis{flex:1;min-width:190px;padding:0 4px}
#slider{display:block;margin:0;width:100%;cursor:pointer}
#ticks{margin:0 5px;display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}
#ticks span{width:0;display:flex;justify-content:center;white-space:nowrap}
#ticks .active{color:var(--teal);font-weight:bold}
#time{font-size:18px;color:var(--teal);font-weight:650}
#play{min-width:78px}
#evidence .history{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:9px;padding-top:12px}
.history figure{margin:0;min-width:0}
.history img{border-radius:5px;display:block;width:100%;margin:5px 0}
.history figcaption{font-size:12px;color:var(--muted)}
.history b{font-size:13px}
.history .hit{color:var(--teal);font-weight:700}
#memoryNote{border-top:1px solid var(--line);padding-top:9px;margin-top:11px}
.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px;margin-top:14px}
.charts figure{margin:0}
.charts figcaption{font-size:13px;color:var(--muted)}
.charts svg{display:block;width:100%;height:auto}
.charts text{font-size:12px;fill:#526777}
.legend{font-size:12px}
.legend span{display:flex;gap:5px;align-items:center}
.wrapper{overflow:auto;margin:14px 0 9px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:13px}
th,td{text-align:right;padding:10px 11px;border-bottom:1px solid #dce6ec}
th{font-weight:560;font-size:12px;background:#edf3f6;color:#385464}
tr:last-child td{border-bottom:0}
th:first-child,td:first-child{text-align:left}
td:first-child{font-weight:600}
tr.focus{background:#eaf7f4}
tr:hover td{background:#f7fafb}
details{margin-top:12px}
summary{color:var(--teal);font-weight:620;cursor:pointer}
details p{margin-top:8px}
code{font-size:12px}
.sources{padding:6px 1px 30px;font-size:13px;color:var(--muted)}
.links{display:flex;flex-wrap:wrap;gap:14px;margin-top:9px}
.route{overflow-wrap:anywhere}
@media(max-width:1160px){#tiles{gap:7px}.tile .title{padding:7px 8px}.nums{padding:6px 8px}.tile .title small{font-size:11px}.nums b{font-size:12px}.top{gap:8px}.top h1{font-size:20px}}
@media(max-width:970px){#tiles{grid-template-columns:repeat(min(3,var(--columns)),minmax(0,1fr))}#evidence .history{grid-template-columns:repeat(4,minmax(0,1fr))}.controls{justify-content:flex-start}.charts{grid-template-columns:1fr}.top{min-height:58px}section{padding:14px}.top h1{font-size:19px}.top nav{gap:13px}}
@media(max-width:665px){main,.top{width:94%}#tiles{grid-template-columns:repeat(2,minmax(0,1fr))}#evidence .history{grid-template-columns:repeat(2,minmax(0,1fr))}.mark{display:none}.top h1{font-size:18px}.top .subtitle{font-size:11px}#headline{font-size:13px}.row,.spread{gap:8px}.tile .title{font-size:13px;gap:5px}.tile .title small{display:none}.nums,.nums b{font-size:11px}.nums .strong{font-size:12px}.controls{gap:7px}#case{width:195px}#versions button{font-size:12px;padding:0 8px;height:34px}#transport{gap:9px;padding:10px}#transport .axis{order:9;flex-basis:100%}#ticks{margin-bottom:3px}.lens{font-size:9px}section h2{font-size:16px}#speed{max-width:92px}.note{font-size:12px}#caseNav{max-width:100%}}
@media(max-width:350px){#tiles{grid-template-columns:1fr}#transport .axis{min-width:0}#case{max-width:150px}}
@media(max-width:1050px){#tiles.six{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:665px){#tiles.six{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:350px){#tiles.six{grid-template-columns:1fr}}
</style>
<header><div class="top"><div class="row">
<div class="mark"><svg viewBox="0 0 40 40" width="41" height="41" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 14V7h8m12 0h8v7M6 25v8h8m12 0h8v-8M6 20Q20 5 34 20 20 35 6 20Z"/><circle cx="20" cy="20" r="4"/></svg></div>
<div><h1>转弯时的车辆与路面</h1><div class="subtitle">V3　/　FlashRender　·　单前视离线回放　·　47 窗</div></div></div>
<nav><a href="#scene">逐帧对照</a><a href="#evidence">历史来源</a><a href="#stats">同窗统计</a><a href="#timing">耗时</a></nav></div></header>
<main>
<section id="scene">
<div class="spread" id="headline"><b id="verdict">正在读取回放记录</b><a href="#stats">查看统计依据 ↓</a></div>
<div class="spread controls">
<div class="row">
<select id="group" aria-label="回放范围"></select>
<div class="pair" id="caseNav"><button class="icon" id="prevCase" aria-label="上一个窗口">‹</button>
<select id="case" aria-label="窗口编号"></select><button class="icon" id="nextCase" aria-label="下一个窗口">›</button></div>
</div>
<div id="versions" aria-label="选择对照步骤"></div>
<label><input type="checkbox" id="boxes">检测框</label>
</div>
<div class="spread" id="clock"><div class="row"><b id="request"></b><span id="place"></span></div><div class="row"><span id="status" role="status" data-state="busy">读取中</span><button id="reset">重置局部</button></div></div>
<div id="tiles"></div>
<p class="note" id="caption"></p>
<div id="transport"><div class="pair"><button class="icon" id="back" aria-label="上一帧">‹</button><button class="action" id="play">▶ 慢放</button><button class="icon" id="next" aria-label="下一帧">›</button></div>
<div class="axis"><input type="range" id="slider" min="1" max="8" step="1" value="8" aria-label="未来第几帧"><div id="ticks"></div></div><span id="time"></span>
<select id="speed" aria-label="播放速度"><option value="2">每秒 2 帧</option><option value="5">每秒 5 帧</option><option value="10">每秒 10 帧</option></select></div>
<p class="note spread" style="margin:9px 0 0"><span id="armTip"></span><span id="route" class="sub route"></span></p>
</section>
<section id="evidence">
<div class="spread"><h2>输入端实际取到了哪些内容？</h2><span class="note" id="span"></span></div>
<div class="history" id="bank"></div><p class="note" id="memoryNote"></p><details id="draftPanel" open><summary>车辆细节在哪一步消失？</summary>
<div id="pipeline"></div><p class="note" id="motion"></p><p class="note" id="diagnostic"></p></details>
</section>
<section id="caseSummary"><div class="spread"><h2>为什么有了车形，仍判为未匹配？</h2><a href="diagnostics/case.png">放大逐级对照 ↗</a></div>
<p class="note">固定案例 curve-01 · 右转 +0.8 秒。原片的右侧车辆在运动草稿中可见。经过相机微调的生成器没有保住车辆。补充组在 Wan 解码前保留部分源特征，重新检出车辆，预测框中心仍偏左约 19 像素。与实拍目视框的交并比为 0.342，低于预定的 0.50。</p>
<p class="note">请求右转 25.45°，融合定位记录为 23.33°。两个视角有差距。回放仍按同一目标时刻直接评分。大右转组共有 5 窗。共同能跟踪转角的只有 4 窗，少掉的就是这个案例。计入本组全部 5 窗时，新增监督组的跟随误差为 4.383°，特征保留组为 0.430°。</p>
<details><summary>看实拍、输入草稿和解码输出</summary><img src="diagnostics/case.png" style="width:100%;max-width:1400px" alt="同一车辆末四帧，依次检查真实录像、输入草稿、编解码、相机特征校正和完整预测"><p class="note">每行的裁剪位置相同。比较后窗、后灯与车身轮廓。原片编解码只用于核验，原片未来画面没有输入预测分支。</p></details></section>
<section id="trend">
<div class="spread"><h2>同一窗口的八帧变化</h2><div id="legend" class="legend row"></div></div>
<div class="charts"><figure><h3>画面差异 · LPIPS ↓</h3><div id="quality"></div><figcaption>纵轴越低，整张画面越接近实拍。局部车辆仍可能消失。</figcaption></figure>
<figure><h3>背景转角 · 度</h3><div id="angles"></div><figcaption>比较背景运动和驾驶请求。右转为正。背景跟踪中断时整条曲线缺测。</figcaption></figure></div>
</section>
<section id="stats">
<div class="spread"><h2>每个行程等权，哪些指标改善了？</h2><select id="statsGroup" aria-label="统计范围"></select></div>
<p class="note" id="scope"></p><p class="note" id="driver"></p><div class="wrapper"><table id="scores"></table></div>
<p class="note" id="statNote"></p>
<details><summary>车辆匹配、跟踪失败与像素汇总</summary><div class="wrapper"><table id="details"></table></div>
<p class="note">匹配数把每帧检测到的车辆分别计数。同一辆车可能多次出现。像素汇总让越界面积大的样本占更大比重。上表按行程等权。</p></details>
<details open><summary>固定验收 · 24 个弯道与 5 个大角度右转</summary><p class="note" id="gates"></p></details>
</section>
<section id="timing">
<h2>生成八帧用了多久？</h2><div class="wrapper"><table id="times"></table></div>
<p class="note">本地 DGX Spark · NVIDIA GB10。每个版本 47 个窗口。单位为秒。分项为中位数，不可直接相加。检索已包含在源条件中。总耗时含实际主机检测时间与推理流水线时间，两者分开测量后相加。P95 表示 95% 的窗口不超过该值。预热、原片预抽帧、写盘、评分及浏览器发布均不计时。</p>
</section>
<section>
<h2>读图方法与证据边界</h2>
<div class="note">
<p>画面来自 comma2k19 前视录像和同窗离线推理。原片每秒 20 帧。每隔 2 个原帧取一帧。只评截止后 0.1～0.8 秒的 8 帧，分辨率为 448 × 256 像素。所有生成画面均由 Wan 直接解码。各组使用同一冻结驾驶分支、同一请求机位、种子 17 和 4 步采样。回放行程参与过早期驾驶开发，无法证明独立行程上的表现。</p>
<p>LPIPS 用神经网络衡量画面差异，越低越好。SSIM 衡量结构相似度，越高越好。两者无单位。所有色差均为 RGB 三通道的平均绝对误差，范围 0～255。越界指原采样点落在 832 × 256 宽图之外。实拍轨迹与请求轨迹有差异。光流通过跟踪背景像素估计画面转角。没有独立的虚拟相机实拍。</p>
<p>检测框来自 YOLOv5s，含小汽车、卡车和公交车，置信分至少 0.35。每帧把实拍框和生成框一对一配对。两个框的重合面积除以合并面积至少为 0.50，才计为匹配。召回率是实拍框中有匹配的比例。检测器与训练标签共用，漏报、遮挡和错位都会影响结果。匹配也无法确认车辆身份。</p>
<p>右转 curve-01 的 +0.5～+0.8 秒另有按实拍目视选定的右侧区域。其单车判断使用同一重合门槛。区域放大只改变查看范围。点击任意整图，可把所有版本的放大区域移到同一处。</p>
</div>
<div class="links" id="links"></div>
</section>
<div class="sources">V3　·　单前视道路录像　/　仅供离线研究。生成画面不能用于驾驶决策。</div>
</main>
<script id="dataset" type="application/json">@@DATA@@</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('dataset').textContent),
 $=id=>document.getElementById(id),
 NAME={truth:'未来实拍',sensor:'上轮扩幅',long:'三秒记忆',track:'运动补偿',focus:'新增监督',guard:'特征保留',aligned:'早期对齐'},
 COLOR={truth:'#105669',sensor:'#677683',long:'#2774c6',track:'#a26317',focus:'#008273',guard:'#7553ba',request:'#172e3e'},
 GROUP={large_right:'大角度右转',right:'全部右弯',curves:'全部弯道',original:'常规路段',all:'全部窗口'},
 DESCR={all:'横向比较同一时刻。点击任意整图可同步定位局部。',
 long:'只增加较早的历史帧。观察过去是否真的拍到转弯后露出的区域。',
 track:'保持生成器不变。根据截止前测得的车影移动调整输入条件。',
 focus:'保持运动补偿与输入条件不变。只更新相机适配器，加入几何和车辆监督。',
 guard:'补充实验。大角度转弯时，在 Wan 解码前学习保留部分源特征。'},
 buttonNames={all:'全部阶段',long:'加长历史',track:'运动补偿',focus:'新增监督',guard:'特征保留'},
 regionSize=[144,72];
const keys=Object.keys(D.cases), variants=['all',...D.arms.slice(1)], state={group:'large_right',key:'curve-01',t:8,mode:'all',pin:null,boxes:false};
let running=false, timer=null, token=0, current=null;
const cache=new Map();
function n(x,places=2){return x==null?'未测':Number(x).toFixed(places)}
function pct(x){return x==null?'未测':n(100*x,1)+'%'}
function int(x){return x.toLocaleString('zh-CN')}
function deg(x){return x==null?'未测':(Math.abs(x)<.005?'':x>0?'右 ':'左 ')+n(Math.abs(x))+'°'}
function word(flag){return flag?'已匹配':'未匹配'}
function status(label,value,cls=''){return '<div class="'+cls+'"><span>'+label+'</span><b>'+value+'</b></div>'}
function menu(id,choices){$(id).replaceChildren(...Object.entries(choices).map(([k,v])=>new Option(v,k)))}
function prefix(){return 'frames/'+state.key+'/'}
function modelList(){
 if(state.mode==='all')return ['truth',...D.arms];
 const j=D.arms.indexOf(state.mode);
 return ['truth',D.arms[j-1],state.mode]
}
function writeHash(){
 const p=new URLSearchParams({case:state.key,t:state.t,mode:state.mode,group:state.group,boxes:+state.boxes});
 try{history.replaceState(null,'','#'+p)}catch(e){}
}
function readHash(){
 const p=new URLSearchParams(location.hash.slice(1));
 if(keys.includes(p.get('case')))state.key=p.get('case');
 if(p.has('group')&&Object.hasOwn(GROUP,p.get('group')))state.group=p.get('group');
 if(!D.tables[state.group].keys.includes(state.key))state.group='all';
 if(variants.includes(p.get('mode')))state.mode=p.get('mode');
 if(Number.isInteger(+p.get('t'))&&+p.get('t')>=1&&+p.get('t')<=8)state.t=+p.get('t');
 state.boxes=p.get('boxes')==='1'
}
function setCase(k){
 pause();state.key=k;state.pin=null;$('group').value=state.group;
 menu('case',Object.fromEntries(D.tables[state.group].keys.map(x=>[x,x+'  ·  '+deg(D.cases[x].request[7])])));
 $('case').value=k;
 show()
}
function setMode(m){pause();state.mode=m;show()}
function setTime(t){pause();state.t=Math.max(1,Math.min(8,t));show()}
function jump(dir){
 const a=D.tables[state.group].keys;setCase(a[(a.indexOf(state.key)+a.length+dir)%a.length])
}
function pause(){running=false;clearTimeout(timer);$('play').textContent='▶ 慢放'}
function step(){
 if(!running)return;
 state.t=state.t%8+1;show()
}
function requestImage(src){
 if(cache.has(src))return cache.get(src);
 const im=new Image();
 const value=new Promise((ok,fail)=>{im.onload=()=>ok(im);im.onerror=()=>{cache.delete(src);fail(new Error(src))};im.src=src});
 cache.set(src,value);if(cache.size>60)cache.delete(cache.keys().next().value);
 return value
}
function region(w,i){
 const b=w.data.truth.boxes[i],manual=w.data.sensor.vehicles[i].manual;
 let x=w.request[7]>0?374:74,y=128,label='转向侧路面';
 if(Math.abs(w.request[7])<1)x=224;
 if(b.length){
  const side=manual?manual.xyxy:b.reduce((a,r)=>{
   function weight(q){return Math.abs(w.request[7])>4?(q[0]+q[2])*Math.sign(w.request[7]):(q[2]-q[0])*(q[3]-q[1])}
   return weight(r)>weight(a)?r:a
  });
  x=(side[0]+side[2])/2;y=(side[1]+side[3])/2;label='实拍车辆'
 }
 if(manual){const q=manual.xyxy;x=(q[0]+q[2])/2;y=(q[1]+q[3])/2;label='右侧目视框'}
 if(state.key==='curve-01'&&!manual){x=398;y=127;label='右侧路面'}
 if(state.pin){[x,y]=state.pin;label='自选位置'}
 const [a,h]=regionSize;
 return [Math.min(448-a,Math.max(0,Math.round(x-a/2))),Math.min(256-h,Math.max(0,Math.round(y-h/2))),a,h,label]
}
function drawBox(ctx,rect,color,width){
 const [x,y,r,b]=rect;
 ctx.lineWidth=width+1.5;ctx.strokeStyle='#001b2ba0';ctx.strokeRect(x,y,r-x,b-y);
 ctx.lineWidth=width;ctx.strokeStyle=color;ctx.strokeRect(x,y,r-x,b-y)
}
function outlines(ctx,id,item,i,thickness){
 if(state.boxes){
  item.boxes[i].forEach((b,j)=>drawBox(ctx,b,id==='truth'?'#64e9ff':
    item.vehicles[i].correct.includes(j)?'#73ffbd':'#ffb071',thickness))
 }
}
function draw(){
 if(!current||$('tiles').children.length!==current.models.length)return;
 const {models,images,w,i}=current, crop=region(w,i),[x,y,a,h,label]=crop;
 const manual=w.data.sensor.vehicles[i].manual;
 for(const [j,id] of models.entries()){
  const c=$('full-'+id),s=$('crop-'+id),item=w.data[id];
  const ctx=c.getContext('2d');ctx.drawImage(images[j],0,0);
  outlines(ctx,id,item,i,2.1);
  ctx.save();ctx.setLineDash([7,5]);drawBox(ctx,[x+.75,y+.75,x+a-.75,y+h-.75],'#fff3b0',1.8);ctx.restore();
  const z=s.getContext('2d');z.save();z.imageSmoothingEnabled=false;z.scale(3,3);z.translate(-x,-y);
  z.drawImage(images[j],0,0);outlines(z,id,item,i,1);z.restore();
 }
 $('caption').textContent='上排为整图，虚线内的 '+a+' × '+h+' 像素放大在下排。'+
  (state.pin?'已固定自选位置，数值仍按原始实拍框统计。':manual?'请看右侧车尾、后窗和灯组能否对上实拍。':
   label==='实拍车辆'?'放大位置由实拍检测框决定。':'放大转向侧或中央路面。')+
  (state.boxes?' 蓝框为实拍，绿框为匹配，橙框为未匹配的生成检测。':' 可打开检测框查看匹配情况。');
 $('reset').disabled=!state.pin
}
function card(w,id,i){
 const v=w.data[id],m=v.metrics?.[i],r=v.vehicles?.[i],qa=w.data.sensor.vehicles[i].manual;
 let sub='',nums='';
 if(id==='truth'){
  sub='录像';nums=status(qa?'右侧车辆':'实拍车辆框',qa?'目视选定':v.boxes[i].length+' 个','strong')+
    status('实车转角',deg(w.recorded[i]))+status('背景跟踪',deg(v.angle?.[i]))+
    status('实拍原帧',w.target[i])+status('实际间隔',n(w.dt[i]*1000,1)+' ms')
 }else{
  sub=id==='sensor'?'基准':id==='guard'?'补充':'第 '+D.arms.indexOf(id)+' 步';
  nums=status(qa?'右侧车辆':'匹配 / 实拍',qa?word(r.manual.generated_matched):r.real?r.matched+' / '+r.real:'无实拍框',
    'strong '+(qa?r.manual.generated_matched?'ok':'no':r.real&&r.matched<r.real?'no':''))+
    status(qa?'目视框色差':'车框色差',n(qa?r.manual.rgb_mae:r.mae))+
    status('背景跟踪',deg(v.angle?.[i]))+status('LPIPS ↓',n(m.lpips,4))+
    status('SSIM ↑',n(m.ssim,4))
 }
 return '<article class="tile"><div class="title"><i class="dot" style="--color:'+COLOR[id]+'"></i>'+NAME[id]+'<small>'+sub+'</small></div>'+
   '<div class="img"><canvas width="448" height="256" data-view="'+id+'" id="full-'+id+'" aria-label="'+NAME[id]+'整图"></canvas></div>'+
   '<div class="img detail"><canvas width="432" height="216" class="zoom" id="crop-'+id+'" aria-label="'+NAME[id]+'同位置放大"></canvas></div>'+
   '<div class="nums">'+nums+'</div></article>'
}
function bank(w,i){
 const src=prefix(),ages=w.bank.map(row=>row.age),span=Math.max(...ages,0),hit=w.bank.reduce((s,x)=>s+x.counts[i],0);
 $('span').textContent='截止原帧 '+w.cutoff+'　·　历史跨度 '+n(span)+' 秒　·　额外取样 '+w.bank.length+' 帧';
 $('bank').style.setProperty('--n',w.bank.length+1);
 $('bank').innerHTML=w.bank.map((q,j)=>'<figure><b>−'+n(q.age,1)+' 秒</b><img alt="截止前 '+n(q.age,1)+' 秒宽图" src="'+src+'past-'+j+'.png"><figcaption>原帧 '+q.id+' · <span class="'+(q.counts[i]?'hit':'')+'">'+int(q.counts[i])+' 点</span></figcaption></figure>').join('')+
  '<figure><b>截止实拍</b><img alt="截止宽图" src="'+src+'cutoff.png"><figcaption>原帧 '+w.cutoff+' · 832 × 256</figcaption></figure>';
 $('memoryNote').textContent='图中点数是当前 +0.'+(i+1)+' 秒画面实际选用的历史采样点。上轮在这一帧有 '+int(w.gaps[i])+' 个点缺少来源。较早历史补回 '+int(hit)+' 个，仍缺 '+int(w.gaps[i]-hit)+' 个。计数在运动补偿前完成，不能证明检索到同一物体。';
 $('draftPanel').hidden=!D.arms.includes('track');
 if(D.arms.includes('track')){
  const pipeline=[['draft','输入草稿']];
  if(w.gate)pipeline.push(['condition','源特征直接解码']);
  pipeline.push(['track','运动补偿输出']);
  if(D.arms.includes('focus'))pipeline.push(['focus','新增监督输出']);
  if(D.arms.includes('guard'))pipeline.push(['guard','特征保留输出']);
  $('pipeline').style.setProperty('--num',pipeline.length);
  $('pipeline').innerHTML=pipeline.map(([id,text])=>'<figure><figcaption>'+text+'</figcaption><img alt="'+text+'" src="'+src+id+'-'+(i+1)+'.png"></figure>').join('');
  $('motion').textContent='图中均为 +0.'+(i+1)+' 秒的同一目标机位。通过筛选的边缘车辆有 '+w.proposals+' 个，参与运动补偿的采样点累计 '+int(w.moved[i])+' 个。请对照车灯、后窗和车身轮廓。';
  $('diagnostic').textContent=w.gate?'源特征直接解码仅供诊断，未计入预测耗时。补充组在解码前保留部分源特征。这一时间块的平均保留权重为 '+pct(w.gate[Math.floor(i/4)])+'，它不代表恢复的像素比例。':
    D.arms.includes('guard')?'本窗请求转角未超过 13.61°。特征保留未启用，最后两格逐像素一致。':'输入草稿用于提供视觉条件，不能作为实拍参照。';
 }
}
async function show(){
 const startTime=performance.now(), rev=++token, w=D.cases[state.key],i=state.t-1,models=modelList(),folder=prefix();
 clearTimeout(timer);writeHash();
 $('status').dataset.state='busy';$('status').textContent='同步加载中';$('tiles').setAttribute('aria-busy','true');
 $('slider').value=state.t;$('time').textContent='+0.'+state.t+' 秒';
 $('back').disabled=i===0;$('next').disabled=i===7;
 [...$('ticks').children].forEach((e,j)=>e.classList.toggle('active',i===j));
 [...$('versions').children].forEach(b=>b.setAttribute('aria-pressed',b.dataset.mode===state.mode?'true':'false'));
 try{
  const images=await Promise.all(models.map(id=>requestImage(folder+id+'-'+(i+1)+'.png')));
  if(rev!==token)return;
  $('tiles').style.setProperty('--columns',models.length);
  $('tiles').classList.toggle('six',models.length===6);
  $('tiles').innerHTML=models.map(id=>card(w,id,i)).join('');
  current={models,w,i,images};
  $('request').textContent='请求 '+deg(w.request[i]);
  $('place').textContent='截止原帧 '+w.cutoff+' → 目标原帧 '+w.target[i]+'　·　车速 '+n(w.speed,1)+' 米/秒';
  $('route').textContent='行程 '+w.route;
  $('armTip').textContent=DESCR[state.mode];
  draw();bank(w,i);charts(w,models,i);
  $('tiles').setAttribute('aria-busy','false');$('status').dataset.state='ready';$('status').textContent='已配对　'+state.t+' / 8';
  if(running)timer=setTimeout(step,Math.max(0,1000/Number($('speed').value)-(performance.now()-startTime)));
 }catch(error){
  if(rev!==token)return;
  pause();current=null;$('tiles').replaceChildren();
  $('status').dataset.state='error';$('status').textContent='读取失败，请检查 '+error.message;
  console.error(error)
 }
}
function lineplot(series,i,precision,unit){
 const nums=series.flatMap(x=>x.values||[]),ymin=Math.min(0,...nums),ymax=Math.max(0,...nums);
 if(!nums.length||ymax===ymin)return '<p class="note">未测</p>';
 const dy=ymax-ymin, high=ymax+dy*.08,low=ymin-dy*.045,x=t=>60+68*t,y=a=>164-(a-low)/(high-low)*146;
 let s='<svg viewBox="0 0 571 207" role="img" aria-label="'+unit+'随预测时间的变化">';
 for(let j=0;j<5;j++){
  let val=ymin+dy*j/4;
  s+='<path d="M60 '+y(val)+' H536" stroke="#dfe5e8" stroke-width="1"/><text x="51" y="'+(y(val)+4)+'" text-anchor="end">'+n(val,precision)+'</text>'
 }
 s+='<path d="M'+x(i)+' 13 V170" stroke="#7c959a" stroke-dasharray="4 3"/>';
 for(let j=0;j<8;j++)s+='<text x="'+x(j)+'" y="187" text-anchor="middle">+0.'+(j+1)+'</text>';
 s+='<text x="559" y="187" text-anchor="middle">秒</text>';
 for(const {id,values} of series){
  if(!values)continue;
  const points=values.map((v,j)=>x(j)+','+y(v)).join(' ');
  s+='<polyline fill="none" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" stroke="'+COLOR[id]+'" points="'+points+'" '+(id==='request'?'stroke-dasharray="6 5"':'')+'/>';
  s+='<circle cx="'+x(i)+'" cy="'+y(values[i])+'" fill="'+COLOR[id]+'" stroke="#fff" stroke-width="1.2" r="4.4"/>'
 }
 return s+'</svg>'
}
function charts(w,models,i){
 const q=models.slice(1).map(id=>({id,values:w.data[id].metrics.map(m=>m.lpips)}));
 const a=models.map(id=>({id,values:w.data[id].angle}));
 a.push({id:'request',values:w.request});
 $('legend').innerHTML=a.map(r=>'<span><i class="dot" style="--color:'+COLOR[r.id]+'"></i>'+(NAME[r.id]||'驾驶请求（虚线）')+(r.values?'':' · 角度未测')+'</span>').join('');
 $('quality').innerHTML=lineplot(q,i,3,'LPIPS');
 $('angles').innerHTML=lineplot(a,i,1,'角度')
}
function table(id,columns,rows){
 $(id).innerHTML='<thead><tr>'+columns.map(c=>'<th scope="col">'+c+'</th>').join('')+'</tr></thead><tbody>'+
 rows.map(([arm,...v])=>'<tr class="'+arm+'"><td>'+NAME[arm]+(arm==='guard'?' · 补充':'')+'</td>'+v.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody>'
}
function stats(){
 const k=$('statsGroup').value,group=D.tables[k], rows=Object.entries(group.records),r=group.records.sensor;
 $('scope').textContent=GROUP[k]+' · '+group.keys.length+' 窗 / '+group.routes+' 个行程。越界色差覆盖 '+group.outsideFrames+' 帧。所有版本及实拍共同可跟踪 '+group.common+' 窗 / '+group.commonRoutes+' 个行程。';
 $('driver').textContent='驾驶请求对记录朝向的平均误差为 '+n(group.driver,3)+'°，末帧为 '+n(group.driverLast,3)+'°。各版本共用驾驶请求。表内的跟随误差衡量生成画面相对请求的偏差。';
 table('scores',['版本','LPIPS ↓','SSIM ↑','PSNR ↑ / dB','越界色差 ↓','车框色差 ↓','车辆召回 ↑','跟随误差 ↓','跟踪失败'],
  rows.map(([a,m])=>[a,n(m.lpips,5),n(m.ssim,4),n(m.psnr_db),n(m.border),n(m.vehicle),pct(m.recall),m.turn==null?'未测':n(m.turn,3)+'°',m.lost.length+' 窗']));
 table('details',['版本','匹配框 / 实拍框','未配对预测框','本组可测窗跟随误差','跟踪无效窗口（含实拍）','越界色差 · 按像素'],
  rows.map(([a,m])=>[a,m.count==null?'未测':m.matched+' / '+m.count,m.extra??'未测',m.available==null?'未测':n(m.available,3)+'°',m.lost.join('、')||'无',n(m.pooled)]));
 $('statNote').textContent='逐帧、逐窗、逐行程等权。车框色差和召回只计有实拍框的帧，覆盖 '+r.withVehicle+' 窗、'+r.vehicleRoutes+' 个行程。跟踪失败仍参加图像评分。越界区域共 '+int(group.pixels)+' 个像素。大角度右转按末帧请求右转超过 13.61° 筛选。PSNR 是图像误差换算的信噪比，越高越好。';
}
function gates(){
 const g=D.tables.large_right.records, results={}, labels={lpips:'画面差异',ssim:'结构相似',outside:'越界色差',coverage:'跟踪覆盖',yaw:'转角跟随',vehicle:'车框色差',recall:'车辆召回',case:'右侧车辆匹配'};
 let lines='';
 for(const a of D.arms.slice(1)){
  const m=g[a], b=g.sensor, c=D.checks[a];
  const match=D.cases['curve-01'].data[a].vehicles[7].manual.generated_matched;
  const f={...c,vehicle:m.vehicle!=null&&b.vehicle!=null&&m.vehicle<b.vehicle,
           recall:m.recall!=null&&b.recall!=null&&m.recall>=b.recall&&m.matched>0,case:match};
  const failures=Object.keys(labels).filter(k=>!f[k]).map(k=>labels[k]);
  results[a]={ok:!failures.length,match};
  const pair=D.paired[a],delta=pair?.sensor&&pair?.[a]?n(pair.sensor.tracking_mae_deg,5)+'° → '+n(pair[a].tracking_mae_deg,5)+'°':'未测';
  lines+='<div style="margin:7px 0"><b>'+NAME[a]+(a==='guard'?'（补充）':'')+'</b>　'+(failures.length?'<span class="no">未通过或缺测</span>　'+failures.join('、'):'<span class="ok">通过</span>')+'。与上轮两两配对的转角误差为 '+delta+'。</div>'
 }
 $('gates').innerHTML='主对照为上轮扩幅。弯道要求 LPIPS、越界色差下降，SSIM 不降，转角误差不升，已可测窗口不丢失。大右转要求车框色差下降、车辆召回不降并实际匹配到车辆。另核查 curve-01 末帧右侧目视框。验收按每一对共同可测窗口判定，上表转角误差使用所有版本的交集。'+lines;
 if(D.checks.guard_vs_focus){
  const diff=D.checks.guard_vs_focus, trial=g.guard, prior=g.focus;
  const flags={...diff,vehicle:trial.vehicle!=null&&prior.vehicle!=null&&trial.vehicle<prior.vehicle,
    recall:trial.recall!=null&&prior.recall!=null&&trial.recall>=prior.recall&&trial.matched>0,case:results.guard.match};
  const failures=Object.keys(labels).filter(k=>!flags[k]).map(k=>labels[k]);
  lines+='<div><b>特征保留与新增监督直接比较</b>　'+(failures.length?'未通过或缺测　'+failures.join('、'):'通过')+'。补充组只对末帧请求的转角绝对值超过 13.61° 的 7 窗启用保留机制。</div>'
 }
 if(D.checks.guard_vs_focus)$('gates').innerHTML+=lines.substring(lines.lastIndexOf('<div><b>特征保留与新增监督'));
 const verdict=a=>(a==='guard'?'补充 · ':'主实验 · ')+NAME[a]+(results[a].ok?'通过验收':'未达标')+'，末帧右侧车'+word(results[a].match);
 $('verdict').textContent=D.preview?'开发预览，仅列已有实测。未生成完整验收结论。':'curve-01　+0.8 秒　/　'+verdict('focus')+(results.guard?'。'+verdict('guard'):'')+'。';
 $('headline').classList.toggle('bad',D.preview||!results.focus?.ok||Boolean(results.guard&&!results.guard.ok))
}
function times(){
 table('times',['版本','总中位数','总 P95','0.8 秒内','视觉与驾驶','源条件','其中检索','主机检测','FlashRender','特征保留','Wan 解码'],
  Object.entries(D.timings).map(([k,z])=>[k,n(z.median,3),n(z.p95,3),z.timely+' / 47',
   ...['observation_uve_drive','source','lookup','detector_cpu','flashrender','feature_gate','wan_decode'].map(a=>z.stages[a]==null?'—':n(z.stages[a],a==='feature_gate'?6:3))]))
}
function init(){
 readHash();
 const choices=Object.fromEntries(Object.keys(GROUP).map(k=>[k,GROUP[k]+' · '+D.tables[k].keys.length+' 窗']));
 menu('group',choices);menu('statsGroup',choices);$('statsGroup').value='curves';
 $('group').onchange=e=>{state.group=e.target.value;const g=D.tables[state.group];setCase(g.keys.includes(state.key)?state.key:g.keys[0])};
 $('statsGroup').onchange=stats;
 $('case').onchange=e=>setCase(e.target.value);
 $('prevCase').onclick=()=>jump(-1);$('nextCase').onclick=()=>jump(1);
 $('versions').innerHTML=variants.map(a=>'<button data-mode="'+a+'">'+buttonNames[a]+'</button>').join('');
 $('versions').onclick=e=>{if(e.target.dataset.mode)setMode(e.target.dataset.mode)};
 $('ticks').innerHTML=Array.from({length:8},(_,i)=>'<span>0.'+(i+1)+'</span>').join('');
 $('slider').oninput=e=>setTime(+e.target.value);
 $('back').onclick=()=>setTime(state.t-1);$('next').onclick=()=>setTime(state.t+1);
 $('play').onclick=()=>{if(running){pause()}else{running=true;$('play').textContent='Ⅱ 暂停';step()}};
 $('boxes').checked=state.boxes;
 $('boxes').onchange=e=>{state.boxes=e.target.checked;writeHash();draw()};
 $('reset').onclick=()=>{state.pin=null;draw()};
 $('tiles').onclick=e=>{
  if(!e.target.dataset.view)return;
  const rect=e.target.getBoundingClientRect();
  state.pin=[448*(e.clientX-rect.left)/rect.width,256*(e.clientY-rect.top)/rect.height];draw()
 };
 document.addEventListener('keydown',e=>{
  if(['SELECT','INPUT','BUTTON','SUMMARY','A'].includes(e.target.tagName)||e.metaKey||e.altKey||e.ctrlKey)return;
  if(e.key==='ArrowLeft'){e.preventDefault();setTime(state.t-1)}
  if(e.key==='ArrowRight'){e.preventDefault();setTime(state.t+1)}
  if(e.code==='Space'){e.preventDefault();$('play').click()}
 });
 document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
 const links=[['六栏慢放','comparison.mp4'],['车辆逐级对照','diagnostics/case.png'],['训练曲线','fit/curves.svg'],['训练方法','../../V3/memory/README.md'],['验收口径','../../V3/memory/PLAN.md'],['车辆逐帧证据','vehicles/sensor-scores.json']];
 if(D.arms.includes('guard'))links.push(['补充口径','../../V3/memory/READOUT.md']);
 for(const a of D.arms){links.push([NAME[a]+'评分',(a==='sensor'?'../v3-turn-20261213/':'')+a+'/metrics.json']);if(a!=='sensor')links.push([NAME[a]+'车辆','vehicles/'+a+'-scores.json'])}
 $('links').innerHTML=links.map(([x,y])=>'<a target="_blank" rel="noopener" href="'+y+'">'+x+' ↗</a>').join('');
 stats();gates();times();setCase(state.key)
}
init()
</script></html>'''


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--browser',action='store_true',help='verify the page with local Chromium')
    args=parser.parse_args()
    build(check=args.check)
    if args.browser:
        browser_test()
