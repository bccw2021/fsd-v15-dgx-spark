"""Last-step diagnostic viewer. Reuse original V4 PNGs, add only 376 late frames.

python3 -B -m V4.late_view [--check] [--browser]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from .viewer import (RUN,DEST,ARMS,ANCHOR,TRUTH,JOINT,BASE,WHITE,DIM,MINT,BLUE,AMBER,
                     read,sha,digest,require,pixels,png,write,reports,summary,validate_frames)

OUT=RUN/'late-view'
TEMPLATE=Path(__file__).with_suffix('.tpl')
NAMES=dict(truth='未来实拍',anchor='V3 原版',zero='V4 关闭修正',v4='V4 每步修正',late='V4 仅末步修正')
COLORS=dict(zip(NAMES,(WHITE,BLUE,AMBER,'#d9b4ff',MINT)))
RIGHT=['curve-01','curve-03','curve-05','curve-07','curve-09']


def imagefile(key,arm,i):
    if arm=='late':return OUT/'frames'/f'{key}-{i}.png'
    return DEST/'frames'/key/f'{arm}-{i}.png'


def gather(check):
    packs=reports(RUN)
    raw=read(RUN/'late/score47.json')
    audit=read(RUN/'late-compare.json')
    require(audit['arm']=='late' and audit['driver_matches_V3']['late']==47,'driver changed')
    require(all(sha(RUN.parents[1]/k)==v for k,v in audit['sha256'].items()),'changed comparison input')
    require(raw['arm']=='late' and raw['noncausal'] is False,'unverified late diagnostic')
    require(all(sha(RUN.parents[1]/k)==v for k,v in raw['sources'].items()),'changed late dependency')
    require(all(raw[k]==packs['v4'][k] for k in ('keys','detector','lpips','environment')),
            'different windows or scoring method')
    require(raw['groups']['large_right']['keys']==RIGHT,'right-turn cohort changed')
    page=(DEST/'index.html').read_text()
    source=page.split('<script id="packet" type="application/json">')[1].split('</script>')[0]
    data=json.loads(source)
    require(not data['preview'] and data['sha']=={k:v['sha'] for k,v in packs.items()},
            'original page corresponds to another result')
    rows={w['key']:w for w in raw['windows']}
    require(list(rows)==raw['keys']==list(data['cases']),'incomplete results')
    packs['late']={**raw,'records':rows}
    real=read(TRUTH)['windows']
    for key,w in data['cases'].items():
        row=rows[key]
        original=packs['v4']['records'][key]
        require(all(row[n]==original[n] for n in
                    ('input_sha256','request_deg','mask_sha256','route','truth_sha256','cutoff')),'different observations')
        d=RUN/'late'/key
        meta=read(d/'result.json')
        clip=pixels(d/'rgb.npy')
        truth=pixels(JOINT/'truth'/(key+'.npy'))
        require(sha(d/'result.json')==row['result_sha256'] and sha(d/'driver.json')==row['driver_sha256']
                and meta['seed']==17 and meta['arm']=='late' and meta['noncausal'] is False and
                digest(truth)==row['truth_sha256'] and digest(clip)==row['rgb_sha256'],'unmatched video')
        frames=validate_frames(row,clip,truth,real[key]['frames'])
        previous={'truth':truth}
        for arm in ARMS:
            previous[arm]=pixels((ANCHOR if arm=='anchor' else RUN/arm)/key/'rgb.npy')
            require(digest(previous[arm])==w['arms'][arm]['raw']==packs[arm]['records'][key]['rgb_sha256'],
                    'changed original output')
        for i in range(1,9):
            png(imagefile(key,'late',i),clip[i],check)
            for arm,version in previous.items():png(imagefile(key,arm,i),version[i],True)
        w['arms']['late']=dict(frames=frames,images=row['images']['mean'])
        w.pop('control')
        w['steps']=meta['steps']
        signal=meta['trace']['control']
        baseline=read(RUN/'v4'/key/'result.json')['trace']['control']
        require(signal['active_by_step']==[False]*(w['steps']-1)+[True] and
                signal['delta_sha']==baseline['delta_sha'],'diagnostic isolation')
    for group in data['groups']:
        g=summary(packs,group)
        checkgroup=audit['groups'][group]
        require(g['common']==checkgroup['joint_angles']['valid_windows'],'different shared angle subset')
        for arm,record in g['arms'].items():
            events=checkgroup['by_arm'][arm]['vehicles_late']
            record['continuous']=events['continuous_pairs']
            record['pairs']=events['real_pairs']
            require(record['late']['matched']==events['matched_boxes'],'inconsistent vehicle counts')
        pair=summary({arm:packs[arm] for arm in ('anchor','zero','late')},group)
        g.update(selected_common=pair['common'],selected_routes=pair['common_routes'],
                 selected={k:v['angle'] for k,v in pair['arms'].items()})
        data['groups'][group]=g
    data.update(names=NAMES,colors=COLORS,old_page=sha(DEST/'index.html'),audit=sha(RUN/'late-compare.json'))
    del data['training']
    data['sha']['late']=sha(RUN/'late/score47.json')
    return data


def contact(data):
    image=Image.new('RGB',(2320,2232),BASE)
    pen=ImageDraw.Draw(image)
    write(image,27,47,'V4   /   仅在最后一步加入修正',38,WHITE,bold=True)
    write(image,2290,47,'追加诊断    ·    大右转 5 窗    ·    同时刻 +0.8 秒    ·    所有模型使用同一驾驶请求',25,MINT,right=True)
    for j,key in enumerate(NAMES):
        write(image,25+456*j,117,NAMES[key],25,COLORS[key],bold=True)
    for i,key in enumerate(RIGHT):
        w=data['cases'][key]
        y=157+394*i
        pen.line((25,y-12,2296,y-12),width=2,fill='#344a57')
        write(image,25,y+14,f"{key}    /    原帧 {w['cut']} → {w['targets'][-1]}    ·    向右 {w['request'][-1]:.2f}°",22,WHITE,bold=True)
        write(image,2290,y+14,'实拍与四个预测均取原图中央 448 × 172 像素。下方为同一位置局部放大 2 倍。',20,DIM,right=True)
        for j,arm in enumerate(NAMES):
            x=25+456*j
            with Image.open(imagefile(key,arm,8)) as img:
                image.paste(img.crop((0,42,448,214)),(x,y+39))
                x0=w['centre']-112
                crop=img.crop((x0,95,x0+224,155)).resize((448,120),Image.Resampling.NEAREST)
                image.paste(crop,(x,y+217))
            real=len(w['boxes'][-1])
            note=f'实拍检出 {real} 框'
            if arm!='truth':
                r=w['arms'][arm]['frames'][-1]
                note=f"匹配 {len(r['match'])} / {real}   ·   LPIPS  {r['lpips']:.4f}"
            write(image,x,y+358,note,20,COLORS[arm])
    write(image,25,2146,'读图时先看右两列的车辆轮廓，再和实拍核对位置。LPIPS 衡量感知差别，越低越接近实拍。每个检测框只配对一次。',24,WHITE)
    write(image,25,2190,'来源    comma2k19 开发回放    ·    4 趟行程    ·    检测框交并比至少 50%    ·    每组均使用 4 步去噪。末步修正沿用原训练权重。',21,DIM)
    return image


def build(check=False):
    require(not any(p.is_symlink() for p in [OUT,OUT/'frames',OUT/'index.html']),'linked output')
    if not check:(OUT/'frames').mkdir(parents=True,exist_ok=True)
    d=gather(check)
    require(all(d['cases'][k]['steps']==4 for k in RIGHT) and d['groups']['large_right']['routes']==4
            and d['groups']['large_right']['arms']['late']['end']['real']==14,'unexpected cohort')
    png(OUT/'comparison.png',np.asarray(contact(d)),check)
    packet=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    template=TEMPLATE.read_text()
    require(template.count('@@DATA@@')==1,'bad page template')
    html=template.replace('@@DATA@@',packet)
    path=OUT/'index.html'
    if check or path.exists():require(path.read_text()==html,'different late viewer')
    else:
        with path.open('x') as h:h.write(html)
    print(path,sha(path),'47 windows, 376 synchronized times, 5 displays')


def browser_check(screenshot=None):
    from playwright.sync_api import sync_playwright
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(args=['--disable-gpu'])
        page=browser.new_page(viewport=dict(width=1540,height=960))
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:errors.append(r.url) if not r.url.startswith('file:') else None)
        page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        page.goto((OUT/'index.html').resolve().as_uri())
        page.wait_for_selector('#shots[data-ready=yes]',timeout=8000)
        require(page.locator('article').count()==5 and page.locator('#win option').count()==5,'initial views')
        if screenshot:page.screenshot(path=str(screenshot))
        page.click('#boxes')
        page.click('article canvas')
        page.click('#prev')
        page.keyboard.press('ArrowRight')
        page.click('#play')
        page.wait_for_timeout(680)
        page.click('#play')
        page.wait_for_selector('#shots[data-ready=yes]',timeout=8000)
        require(page.evaluate("idx!==7 && boxes"),'playback or boxes')
        page.select_option('#group','all')
        count=page.evaluate("""async ()=>{
          let n=0;
          for(const k of data.groups.all.keys){
            $('win').value=k;$('win').dispatchEvent(new Event('change'));
            for(let i=0;i<8;i++){
              $('rail').children[i].click();
              for(let j=0;j<1000 && $('shots').dataset.ready==='no';j++)
                await new Promise(resolve=>setTimeout(resolve,3));
              if(key!==k||idx!==i||$('shots').dataset.ready!=='yes'||
                 !cols.every(a=>panels[a].img.src.endsWith('/'+src(k,a,i).replace('../',''))))
                   throw Error('image mismatch '+k+' '+i);
              n++;
            }
          }
          return n;
        }""")
        require(count==376,'missing timeline')
        for width in (360,600,850,1200,1400,1800):
            page.set_viewport_size(dict(width=width,height=900))
            require(page.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),'overflow')
        browser.close()
    require(not errors,errors)
    print('47 × 8 paired times, five images, playback, refocus, detections, six widths, offline only.')


if __name__=='__main__':
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('--check',action='store_true')
    cmd.add_argument('--browser',action='store_true')
    flags=cmd.parse_args()
    build(flags.check)
    if flags.browser:browser_check()
