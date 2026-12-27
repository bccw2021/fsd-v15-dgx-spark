"""Lossless single-camera A/B viewer. Retain the old PNGs in their original directories.

python3 -B -m V4.region.view [--wait 1800] [--check] [--browser]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from V4.late_view import RIGHT, imagefile as old_imagefile
from V4.viewer import (ROOT, RUN as OLD, ANCHOR, JOINT, TRUTH, GROUPS, BASE, WHITE, DIM, BLUE,
                       AMBER, MINT, write, read, sha, digest, png, require, pixels, summary,
                       validate_frames, CENTRES, FROZEN)

RUN=ROOT/'runs/v4-region-20261214'
OUT=RUN/'viewer'
TEMPLATE=Path(__file__).with_suffix('.tpl')
NAMES=dict(truth='未来实拍', anchor='V3 原版', zero='V4 关闭修正', late='V4 原末步版', region='V4 分区域版')
ARMS=tuple(NAMES)[1:]
COLORS=dict(zip(NAMES,(WHITE,BLUE,AMBER,'#d9b4ff',MINT),strict=True))


def imagefile(key,arm,i):
    if arm=='region':return OUT/'frames'/f'{key}-{i}.png'
    return old_imagefile(key,arm,i)


def case(k,ref,packs,real,audit,check):
    target=pixels(JOINT/'truth'/(k+'.npy'))
    require(ref['key']==k and ref['route']==real['route'] and len(real['frames'])==8 and
            digest(target)==real['digest']==ref['truth_sha256'], k+' label mismatch')
    ids=ref['raw_frame_indices']
    ms=1000*(np.asarray(ref['timestamps_s'])-ref['timestamps_s'][0])
    require(ids==[ref['cutoff']+2*i for i in range(9)] and
            abs(ms-np.arange(9)*100).max()<25, k+' wrong frame numbers')
    base=packs['anchor']['records'][k]
    masks=ANCHOR/k/'masks.npz'
    require(sha(masks)==base['mask_sha256'],k+' visibility masks changed')
    with np.load(masks,allow_pickle=False) as m:
        outside,void=m['outside'],m['void']
    require(not (void & ~outside).any(),k+' void mask')
    for i in range(8):
        png(imagefile(k,'truth',i+1),target[i+1],True)
        tint=np.zeros_like(target[i+1])
        tint[outside[i]]=[45,196,241]
        tint[void[i]]=[255,145,43]
        png(old_imagefile(k,'region',i+1),tint,True)
    outputs={}
    shifts=[]
    for arm,folder in [('anchor',ANCHOR),('zero',OLD/'zero'),('late',OLD/'late'),('region',RUN/'region')]:
        path=folder/k
        score=packs[arm]['records'][k]
        rec=read(path/'result.json')
        clip=pixels(path/'rgb.npy')
        require(sha(path/'result.json')==score['result_sha256'] and
                sha(path/'driver.json')==rec['driver_sha256'] and
                score['rgb_sha256']==digest(clip) and
                score['truth_sha256']==real['digest'] and score['input_sha256']==digest(target[0]) and
                score['cutoff']==ids[0] and score['route']==ref['route'] and
                score['request_deg']==base['request_deg'] and score['mask_sha256']==base['mask_sha256'] and
                rec['seed']==17 and (arm=='anchor' or rec['noncausal'] is False), k+' unmatched '+arm)
        for i in range(8):
            png(imagefile(k,arm,i+1),clip[i+1],arm!='region' or check)
        if arm=='zero':
            baseline=clip
        elif arm=='region':
            delta=np.abs(clip[1:].astype(np.int16)-baseline[1:]).mean(-1)
            for i,diff in enumerate(delta,1):
                view=np.rint(np.clip(diff/32,0,1)*255).astype(np.uint8)
                png(OUT/'frames'/f'{k}-diff-{i}.png',np.repeat(view[...,None],3,-1),check)
                shifts.append(float(diff.mean()))
        frames=validate_frames(score,clip,target,real['frames'])
        outputs[arm]=dict(frames=frames,seconds=score['seconds']['total'],rgb=score['rgb_sha256'])
    # Each stage gets two maps covering the first and last four frames.
    path=RUN/'region'/k
    gatefile=path/'gate.npy'
    gate=np.load(gatefile,allow_pickle=False)
    meta=read(path/'result.json')
    steps=meta['steps']
    signal=meta['trace']['control']
    require(sha(gatefile)==audit['controls'][k]['region']['gate_file_sha'] and
            gate.shape==(2,1,16,28) and 0<=gate.min()<=gate.max()<=.950001 and
            abs(float(gate.mean())-signal['gate_mean'])<1e-5 and
            signal['active_by_step']==[False]*(steps-2)+[True,True], k+' inconsistent schedule')
    stages=signal['stages']
    require(len(stages)==2, k+' bad stage count')
    gate_rows=[]
    for i,name in enumerate(('early_gate','gate8')):
        raw=np.load(path/(name+'.npy'),allow_pickle=False)
        require(raw.shape==(2,1,32,56) and digest(raw)==signal['hashes'][i]['gate']
                and 0<=raw.min()<=raw.max()<=(.180001,.950001)[i] and
                abs(float(raw.mean())-stages[i]['gate_mean'])<1e-5,k+' gate source mismatch')
        pooled=raw.reshape(2,1,16,2,28,2).mean((3,5))
        if i==1:
            require(np.allclose(pooled,gate,rtol=1e-6,atol=1e-7),k+' changed final pooling')
            pooled=gate
        gate_rows.append([dict(grid=a.flatten().tolist(),mean=float(a.mean()),maximum=float(a.max()),
                               nonzero=int(np.count_nonzero(a))) for a in pooled])
    return dict(route=ref['route'],cut=ids[0],targets=ids[1:],ms=ms[1:].round(4).tolist(),
                speed=ref['speed_mps'],recorded=ref['recorded']['yaw_right_deg'],
                request=base['request_deg'],boxes=[[b['xyxy'] for b in x] for x in real['frames']],
                outside=[float(a.mean()) for a in outside],void=[float(a.mean()) for a in void],
                steps=steps,centre=CENTRES.get(k,224),arms=outputs,gate=gate_rows,stages=stages,shifts=shifts)


def summarize(packs,name,audit):
    g=summary(packs,name)
    ref=audit['groups'][name]
    require(g['common']==ref['joint_without_v4']['valid_windows'] and
            g['common_routes']==ref['joint_without_v4']['valid_routes'],name+' angle coverage changed')
    for arm,obj in g['arms'].items():
        raw=packs[arm]['groups'][name]
        verify=ref['by_arm'][arm]
        event=verify['vehicles_late']
        require(raw['images']==verify['images'] and raw['end']['matched']==verify['vehicles_end']
                and raw['late']['matched']==event['matched_boxes'],name+' box mismatch')
        obj.update(continuous=event['continuous_pairs'],pairs=event['real_pairs'])
        require([row['t_ds'] for row in raw['series']]==list(range(1,9)),name+' series times')
        obj['series']=[dict(lpips=q['images']['lpips'],matched=q['vehicles']['matched'],
                            real=q['vehicles']['real'],outside=q['outside']['mae'],
                            windows=q['outside']['windows']) for q in raw['series']]
        if g['common']:
            value=ref['joint_without_v4']['route_mean'][arm]['tracking_mae_deg']
            require(abs(value-obj['angle'])<1e-7,'angular mean drift')
    g['zones']=audit['pixel_regions']['groups'][name]
    return g


def gather(check):
    audit=read(RUN/'verdict.json')
    require(audit['arm']=='region' and audit['driver_matches_V3']['region']==47 and
            all(sha(ROOT/k)==h for k,h in audit['sha256'].items()),'incomplete audit')
    require(sha(JOINT/'score.json')==FROZEN[JOINT/'score.json'],'changed sensor records')
    joint=read(JOINT/'score.json')
    refs={r['key']:r for name in ('original','curves') for r in joint[name]['windows']}
    real=read(TRUTH)['windows']
    packs={}
    for arm in ARMS:
        path=(RUN if arm=='region' else OLD)/arm/'score47.json'
        r=read(path)
        rows={w['key']:w for w in r['windows']}
        require(list(rows)==r['keys'] and len(rows)==47 and set(rows)==set(refs) and
                r['noncausal'] is False and r['arm']==arm and
                all(sha(ROOT/f)==h for f,h in r['sources'].items()),arm+' source drift')
        if arm!='anchor':
            require(all(r[f]==packs['anchor'][f] for f in ('keys','environment','lpips','detector')),
                    arm+' incompatible records')
        packs[arm]=dict(**r,records=rows,sha=sha(path))
    require(sha(TRUTH)==packs['anchor']['sources'][str(TRUTH.relative_to(ROOT))],'unverified detection labels')
    groups={k:summarize(packs,k,audit) for k in GROUPS}
    cases={k:case(k,refs[k],packs,real[k],audit,check) for k in packs['anchor']['keys']}
    require(groups['large_right']['keys']==RIGHT and groups['large_right']['routes']==4 and
            groups['large_right']['arms']['region']['end']['real']==14 and
            all(cases[k]['steps']==4 for k in RIGHT),'right-turn sample drift')
    return dict(groups=groups,cases=cases,colors=COLORS,names=NAMES,passed=audit['performance_pass'],
                audits=sha(RUN/'verdict.json'),sources={a:r['sha'] for a,r in packs.items()})


def contact(d):
    image=Image.new('RGB',(2320,2232),BASE)
    pen=ImageDraw.Draw(image)
    write(image,27,47,'V4   /   分区域修正去噪速度',38,WHITE,bold=True)
    write(image,2290,47,'大右转 5 窗    ·    同时刻 +0.8 秒    ·    冻结驾驶分支    ·    4 步去噪',25,MINT,right=True)
    for j,key in enumerate(NAMES):
        write(image,25+456*j,117,NAMES[key],25,COLORS[key],bold=True)
    for i,key in enumerate(RIGHT):
        w=d['cases'][key]
        y=157+394*i
        pen.line((25,y-12,2296,y-12),width=2,fill='#344a57')
        write(image,25,y+14,f"{key}    /    原帧 {w['cut']} → {w['targets'][-1]}    ·    请求右转 {w['request'][-1]:.2f}°",22,WHITE,bold=True)
        write(image,2290,y+14,'上图为中央 448 × 172 像素。下图在同一位置局部放大 2 倍。指标用完整的 448 × 256 像素计算。',20,DIM,right=True)
        for j,arm in enumerate(NAMES):
            x=25+456*j
            with Image.open(imagefile(key,arm,8)) as img:
                image.paste(img.crop((0,42,448,214)),(x,y+39))
                x0=w['centre']-112
                crop=img.crop((x0,86,x0+224,166)).resize((448,160),Image.Resampling.NEAREST)
                image.paste(crop.crop((0,20,448,140)),(x,y+217))
            n=len(w['boxes'][-1])
            note=f'实拍检出 {n} 框'
            if arm!='truth':
                r=w['arms'][arm]['frames'][-1]
                m=f"匹配 {len(r['match'])} / {n}" if n else '实拍无框'
                note=f"{m}   ·   LPIPS  {r['lpips']:.4f}"
            write(image,x,y+358,note,20,COLORS[arm])
    write(image,25,2146,'先看右两列的车灯与车身，再对照实拍和 V3。LPIPS 衡量感知差别，越低越好。框的重合面积至少占并集的 50% 才计为匹配。',24,WHITE)
    write(image,25,2190,'来源    comma2k19 前视录像    ·    4 趟开发行程    ·    末帧车辆框由 YOLOv5s 检测。原末步版调相机条件，分区域版调最后两步的去噪速度。',21,DIM)
    return image


def build(check=False):
    require(not any(p.is_symlink() for p in [OUT,OUT/'frames',OUT/'index.html']),'linked output')
    if not check:(OUT/'frames').mkdir(parents=True,exist_ok=True)
    from .training_plot import diagram
    diagram(check)
    d=gather(check)
    png(OUT/'comparison.png',np.asarray(contact(d)),check)
    packet=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    template=TEMPLATE.read_text()
    require(template.count('@@DATA@@')==1,'bad page template')
    html=template.replace('@@DATA@@',packet)
    path=OUT/'index.html'
    if check or path.exists():require(path.read_text()==html,'different viewer')
    else:
        with path.open('x') as h:h.write(html)
    print(path,sha(path),'47 windows, 376 paired times, 5 displays')

def browser_check(*,screenshot=None):
    from playwright.sync_api import sync_playwright
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(args=['--disable-gpu'])
        page=browser.new_page(viewport=dict(width=1630,height=1180))
        page.set_default_timeout(8500)
        page.on('pageerror',lambda exc:errors.append(str(exc)))
        page.on('request',lambda req:errors.append(req.url) if not req.url.startswith('file:') else None)
        page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        page.goto((OUT/'index.html').resolve().as_uri())
        def ready():
            page.wait_for_selector('#shots[data-ready=yes]')
        ready()
        require(page.locator('article').count()==5 and page.locator('#win option').count()==5 and
                page.locator('#summary tr').count()==4,'unexpected initial layout')
        require(page.evaluate("Array.from(document.images).every(t=>t.complete && t.naturalWidth===1580)"),'training graph')
        if screenshot:page.screenshot(path=str(screenshot),full_page=True)
        page.hover('#map1')
        require('平均系数' in page.locator('#probe').inner_text(),'unavailable gate values')
        page.click('#boxes')
        page.locator('article canvas').first.click()
        page.click('#prev')
        ready()
        page.keyboard.press('ArrowRight')
        page.click('#play')
        page.wait_for_timeout(680)
        page.click('#play')
        ready()
        require(page.evaluate("idx!==7 && boxes"),'playback or detections')
        for m in ('lpips','outside','matched'):
            page.select_option('#metric',m)
            page.locator('#chart').click()
            ready()
            require(page.locator('#chart-readout div').count()==4,'missing series')
        for g in GROUPS:
            page.select_option('#group',g)
            ready()
            require(page.locator('#zone-body tr').count()==3,'missing regions')
        page.select_option('#group','all')
        count=page.evaluate("""async ()=>{
          let n=0;
          for(const k of data.groups.all.keys){
            $('win').value=k;$('win').dispatchEvent(new Event('change'));
            for(let i=0;i<8;i++){
              $('rail').children[i].click();
              for(let j=0;j<1000 && $('shots').dataset.ready==='no';j++)
                await new Promise(resolve=>setTimeout(resolve,3));
              if(key!==k || idx!==i || $('shots').dataset.ready!=='yes' ||
                 !cols.every(a=>panels[a].img.src===new URL(src(k,a,i),location.href).href) ||
                 mask.src!==new URL(src(k,'mask',i),location.href).href ||
                 !$('b'+Math.floor(i/4)).classList.contains('active') ||
                 !$('stamp').textContent.includes('目标原帧 '+data.cases[k].targets[i]) ||
                 !$('sample').href.endsWith('/'+k+'/result.json') ||
                 $('clock').textContent!==time(i)+' 秒')
                   throw Error('image, time or gate mismatch '+k+' '+i);
              for(let stage=0;stage<2;stage++){
                $('stage').value=String(stage);$('stage').dispatchEvent(new Event('change'));
                for(let j=0;j<2;j++){
                  const px=$('map'+j).getContext('2d').getImageData(0,0,28,16).data;
                  if(!data.cases[k].gate[stage][j].grid.every((v,t)=>px[4*t]===Math.round(23+232*v)))
                      throw Error('rescaled gate '+k+' '+j);
                }
              }
              n++;
            }
          }
          return n;
        }""")
        require(count==376,'missing timeline')
        page.locator('#right button').first.click()
        ready()
        for width in (360,480,600,770,850,1130,1200,1400,1800):
            page.set_viewport_size(dict(width=width,height=900))
            require(page.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),
                    'horizontal overflow at '+str(width))
        browser.close()
    require(not errors,errors)
    print('47 × 8 paired times. Five images, gate scale, playback, zoom, coverage masks, detections, curves, nine widths. Offline only.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--browser',action='store_true')
    parser.add_argument('--wait',type=int,default=0)
    flags=parser.parse_args()
    if flags.wait:
        due=time.monotonic()+flags.wait
        while not (RUN/'verdict.json').is_file():
            if time.monotonic()>=due:raise TimeoutError('waiting for completed CPU scoring')
            time.sleep(2)
    build(flags.check)
    if flags.browser:browser_check()
