"""Export the 47-window V4 comparison as local lossless data and a static viewer.

python3 -B -m V4.viewer [--check]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw

from V3.evaluate import JOINT, FROZEN, ROOT, read, pixels, require, sha
from V3.viewer import digest, png, PALETTE
from V3.occlusion.media import write
from .figures import RUN, DEST, BASE, WHITE, DIM, MINT, BLUE, AMBER, export

ANCHOR = ROOT/'runs/v3-reentry-20261214/anchor'
TRUTH = ROOT/'runs/v3-memory-20261213/vehicles/truth-boxes.json'
TEMPLATE = Path(__file__).with_suffix('.tpl')
ARMS = ('anchor','zero','v4')
COLUMNS = ('truth', *ARMS)
COLORS = dict(zip(COLUMNS,(WHITE,BLUE,AMBER,MINT)))
NAMES = dict(truth='未来实拍',anchor='V3 原版',zero='V4 关闭新模块',v4='V4 训练后')
GROUPS = dict(all='全部',original='常规',curves='弯道',large='大转角',large_right='大右转')
EXPECTED = dict(all=47,original=23,curves=24,large=7,large_right=5)
CENTRES = {'curve-01':333,'curve-03':142,'curve-04':112,'curve-05':243,
           'curve-06':114,'curve-07':336,'curve-09':336,
           'x02349b157c70d92e-007':217,'x08c3beb63f52a916-002':159,'tr3':262}


def reports(root):
    """Require a fully scored, history-only replay on the same inputs."""
    packs={}
    for arm in ARMS:
        path=root/arm/'score47.json'
        raw=read(path)
        windows={row['key']:row for row in raw['windows']}
        require(raw['arm']==arm and raw['noncausal'] is False and len(windows)==47 and
                raw['keys']==list(windows),f'unpaired report {arm}')
        require(all(sha(ROOT/f)==h for f,h in raw['sources'].items()),f'changed dependency {arm}')
        if arm!='anchor':
            first=packs['anchor']
            require(all(raw[k]==first[k] for k in ('keys','detector','lpips','environment')),
                    f'incompatible protocol {arm}')
        for k,n in EXPECTED.items():
            require(len(set(raw['groups'][k]['keys']))==n
                    and raw['groups'][k]['frames']==n*8,f'changed group {arm}/{k}')
        packs[arm]={**raw,'records':windows,'sha':sha(path)}
    return packs


def validate_frames(row,clip,target,truth_boxes):
    out=[]
    detectable=row['stats'] is not None
    if detectable:
        err=np.abs(np.asarray(row['flow']['angles_deg'])-row['request_deg'])
        require(abs(float(err.mean())-row['stats']['tracking_mae_deg'])<1.e-7,'angle mismatch')
    for i in range(8):
        item=row['images']['frames'][i]
        c=row['vehicle'][i]
        boxes=row['predictions'][i]
        real=truth_boxes[i]
        mae=np.abs(clip[i+1].astype(np.int16)-target[i+1]).mean()
        require(c['real']==len(real) and c['predicted']==len(boxes)
                and len(c['pairs'])==c['matched'] and abs(mae-item['mae'])<1.e-7,'unpaired score')
        match={p['pred_index']:p['real_index'] for p in c['pairs']}
        require(len(match)==len(set(match.values()))==c['matched'] and
                all(0<=pr<len(boxes) and 0<=tr<len(real) for pr,tr in match.items()),'invalid match')
        measured=row['flow']['angles_deg'][i] if detectable else None
        region=row['outside']['frames'][i]
        out.append(dict(lpips=item['lpips'],ssim=item['ssim'],psnr=item['psnr_db'],mae=item['mae'],
                        boxes=[b['xyxy'] for b in boxes],match=match,
                        tracked=measured,angle=abs(measured-row['request_deg'][i]) if detectable else None,
                        outside=region['metrics']['trial']['mae'] if region['pixels'] else None))
    return out


def window(key,ref,truth_doc,packs,folder,root,check):
    """Anchors, masks and future labels are shared by all three outputs."""
    path=folder/'frames'/key
    require(not path.is_symlink(),'linked output')
    if not check:path.mkdir(exist_ok=True)
    truth=pixels(JOINT/'truth'/(key+'.npy'))
    boxes=truth_doc['frames']
    anchor=packs['anchor']['records'][key]
    require(ref['key']==key and ref['route']==truth_doc['route'] and len(boxes)==8 and
            ref['truth_sha256']==truth_doc['digest']==digest(truth)
            and digest(truth[0])==anchor['input_sha256'],'truth signature')
    ids=ref['raw_frame_indices']
    times=np.array(ref['timestamps_s'])
    dt=(times-times[0])*1000.
    require(ids==[ref['cutoff']+i*2 for i in range(9)] and
            np.max(np.abs(dt-np.arange(9)*100))<25,'frame pair outside tolerance')
    mask_path=ANCHOR/key/'masks.npz'
    require(sha(mask_path)==anchor['mask_sha256'],'changed reference mask')
    with np.load(mask_path,allow_pickle=False) as q:
        masks={k:q[k] for k in ('outside','void')}
    for i in range(8):
        png(path/f'truth-{i+1}.png',truth[i+1],check)
        region=np.zeros_like(truth[i+1])
        region[masks['outside'][i]]=[45,196,241]
        region[masks['void'][i]]=[255,145,43]
        png(path/f'region-{i+1}.png',region,check)
    data={}
    control=None
    for arm in ARMS:
        row=packs[arm]['records'][key]
        place=(ANCHOR if arm=='anchor' else root/arm)/key
        clip=pixels(place/'rgb.npy')
        require(row['route']==ref['route'] and row['cutoff']==ref['cutoff']
                and row['truth_sha256']==ref['truth_sha256'] and row['rgb_sha256']==digest(clip)
                and sha(place/'result.json')==row['result_sha256']
                and all(row[n]==anchor[n] for n in ('request_deg','input_sha256','mask_sha256')),
                'source, timing or output mismatch '+arm+'/'+key)
        if root==RUN and arm!='anchor':
            meta=read(place/'result.json')
            require(meta['stage']=='causal V4' and meta['arm']==arm and meta['seed']==17 and
                    sha(place/'driver.json')==row['driver_sha256'],'different driver/origin')
            event=meta['trace']['control']
            require((event['changed']>0)==(arm=='v4'),'control not switched')
            if arm=='v4':
                path_gate=place/'gate.npy'
                gate=np.load(path_gate,allow_pickle=False)
                require(gate.shape==(2,1,16,28) and 0<=gate.min()<=gate.max()<=1 and
                        abs(float(gate.mean())-event['gate_mean'])<1e-6,'bad gate record')
                control=dict(sha=sha(path_gate),changed=event['changed'],rms=event['rms'],
                             total=int(np.prod(event['target_shape'])),
                             blocks=[dict(min=float(g.min()),max=float(g.max()),mean=float(g.mean()),
                                          grid=np.rint(g.ravel()*255).astype('uint8').tolist()) for g in gate])
        frames=validate_frames(row,clip,truth,boxes)
        for i in range(8):
            region=row['outside']['frames'][i]
            require(int(masks['outside'][i].sum())==region['pixels']
                    and int(masks['void'][i].sum())==region['void_pixels'],'mask mismatch')
            frame=clip[i+1]
            png(path/f'{arm}-{i+1}.png',frame,check)
            delta=np.abs(frame.astype(np.int16)-truth[i+1]).sum(-1)
            png(path/f'{arm}-heat-{i+1}.png',PALETTE[delta.clip(max=192)],check)
        data[arm]=dict(frames=frames,images=row['images']['mean'],seconds=row['seconds']['total'],
                       raw=row['rgb_sha256'])
    return dict(route=ref['route'],cut=ids[0],targets=ids[1:],ms=dt[1:].round(4).tolist(),
                speed=ref['speed_mps'],recorded=ref['recorded']['yaw_right_deg'],request=anchor['request_deg'],
                boxes=[[b['xyxy'] for b in x] for x in boxes],
                outside=[float(m.mean()) for m in masks['outside']],
                void=[float(m.mean()) for m in masks['void']],arms=data,centre=CENTRES.get(key,224),
                control=control)


def summary(packs,group):
    """Use identical valid trajectories across all arms for angular comparisons."""
    base=packs['anchor']['groups'][group]
    keys=base['keys']
    regular=[k for k in keys if all(p['records'][k]['stats'] is not None for p in packs.values())]
    routes={k:packs['anchor']['records'][k]['route'] for k in keys}
    common_routes=sorted({routes[k] for k in regular})
    result={}
    for arm,p in packs.items():
        rows=p['records']
        g=p['groups'][group]
        require(g['keys']==keys and len(set(routes.values()))==g['routes'],'group drift')
        controls={k:g[k] for k in ('images','latency_s')}
        by_trip=[mean(rows[k]['stats']['tracking_mae_deg'] for k in regular if routes[k]==route)
                 for route in common_routes]
        controls.update(valid=g['angle']['valid_windows'],angle=mean(by_trip) if by_trip else None,
                        late_outside=g['late_outside']['mae'])
        for field,indices in (('late',range(4,8)),('end',[7])):
            block=g[field]
            controls[field]={f:block[f] for f in ('real','matched','predicted','strict')}
            for f in ('real','matched','predicted'):
                require(sum(rows[k]['vehicle'][i][f] for k in keys for i in indices)==block[f],
                        'vehicle denominator mismatch')
        result[arm]=controls
    return dict(keys=keys,label=GROUPS[group],routes=base['routes'],common=len(regular),common_routes=len(common_routes),
                outside_windows=base['late_outside']['windows'],arms=result)


def strip(folder,data,selection):
    """One deterministic full crop for each column. No annotations in the source pixels."""
    c=Image.new('RGB',(1890,1832),BASE)
    pen=ImageDraw.Draw(c)
    write(c,30,47,'V4   /   同一时刻，四种画面对照',34,WHITE,bold=True)
    write(c,1858,47,'+0.8 秒    ·    实拍只用于核对    ·    右两列相差一项控制',24,MINT,right=True)
    for j,n in enumerate(COLUMNS):
        write(c,30+461*j,112,NAMES[n],27,COLORS[n],bold=True)
    for i,(key,caption) in enumerate(selection):
        w=data['cases'][key]
        y=178+i*516
        pen.line((30,y-34,1860,y-34),fill='#2a414f',width=2)
        write(c,30,y,caption+'    /    '+key,23,WHITE,bold=True)
        write(c,1860,y,f"截止原帧 {w['cut']}  →  目标原帧 {w['targets'][-1]}    ·    驾驶请求 {w['request'][-1]:+.2f}°",21,DIM,right=True)
        x0=w['centre']-112
        for j,arm in enumerate(COLUMNS):
            x=30+j*461
            with Image.open(folder/'frames'/key/f'{arm}-8.png') as img:
                c.paste(img,(x,y+25))
                crop=img.crop((x0,86,x0+224,166)).resize((448,160),Image.Resampling.NEAREST)
                c.paste(crop,(x,y+288))
            if arm=='truth':
                text=f'实拍检测 {len(w["boxes"][-1])} 框   ·   下图局部放大 2 倍'
            else:
                values=w['arms'][arm]['frames'][-1]
                text=f"LPIPS  {values['lpips']:.4f}    ·    SSIM  {values['ssim']:.4f}"
            write(c,x,y+471,text,19,COLORS[arm])
    write(c,30,1737,'前两行用固定样本。末行按 V4 整窗 8 帧的 LPIPS 均值取最大值。各列使用相同位置。角度向右为正。',22,WHITE)
    write(c,30,1781,'来源    comma2k19 单前视开发回放   ·   448 × 256 像素   ·   图下指标按末帧计算。LPIPS 越低越好，SSIM 越高越好。',21,DIM)
    return c


def build(check=False,*,root=RUN,folder=DEST):
    require((root==RUN and folder==DEST) or ROOT not in folder.resolve().parents,
            'fixture cannot be exported into the project')
    require(not any(p.is_symlink() for p in [folder,folder/'frames',folder/'index.html']),'linked output')
    if not check:(folder/'frames').mkdir(parents=True,exist_ok=True)
    packs=reports(root)
    require(sha(JOINT/'score.json')==FROZEN[JOINT/'score.json'] and
            sha(TRUTH)==packs['anchor']['sources'][str(TRUTH.relative_to(ROOT))],'unverified source')
    joint=read(JOINT/'score.json')
    windows={w['key']:w for g in ('original','curves') for w in joint[g]['windows']}
    real=read(TRUTH)['windows']
    order=packs['anchor']['keys']
    require(len(windows)==47 and set(order)==windows.keys(),'wrong replay cohort')
    def emit(k):
        return k,window(k,windows[k],real[k],packs,folder,root,check)
    with ThreadPoolExecutor(max_workers=4) as io:
        cases=dict(io.map(emit,order))
    groups={k:summary(packs,k) for k in GROUPS}
    worst=max(cases,key=lambda k:cases[k]['arms']['v4']['images']['lpips'])
    focus=[('curve-05','桥下白车'),('x02349b157c70d92e-007','常规路段'),(worst,'感知差别最大')]
    t=export(root,folder,check)
    data=dict(cases=cases,groups=groups,names=NAMES,colors=COLORS,training=t,sha={k:p['sha'] for k,p in packs.items()},
              preview=root!=RUN)
    png(folder/'comparison.png',np.asarray(strip(folder,data,focus)),check)
    html=folder/'index.html'
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    template=TEMPLATE.read_text()
    require(template.count('@@DATA@@')==1,'template')
    page=template.replace('@@DATA@@',payload)
    if check or html.exists():require(html.read_text()==page,'changed comparison HTML')
    else:
        with html.open('x') as stream:stream.write(page)
    print(html,sha(html),'47 windows, 376 paired times, 1,504 original PNGs. Highest LPIPS',worst)
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    build(parser.parse_args().check)
