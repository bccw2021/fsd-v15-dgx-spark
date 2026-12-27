"""Five right turns, original cutoff / same-time draft / generated comparisons.

python3 -B -m V4.recover.view NAME [OTHER ...] [--check] [--browser]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from V4.trace.view import (ROOT, JOINT, TRUTH, RIGHT, FROZEN, ANCHOR, ACCENT, INK, MUTED,
                           RUN as EARLIER, report, detections, digest, pixels, png, read, require, sha, write)

RUN = ROOT / 'runs/v4-recover-20261214'
OUT = RUN / 'viewer'
WIDE = ROOT / 'runs/v2-camera-wide-20261213/wide'
TEMPLATE = Path(__file__).with_suffix('.tpl')
NAMES = dict(wide='截止宽图', draft='自适应版草稿', adaptive='自适应版生成', truth='未来实拍')


def take_reports(arms):
    docs = {}
    evidence = {}
    for name in ('adaptive', 'draft'):
        records, path, raw = report(name)
        if name == 'adaptive':
            detector = raw['detector']
            require(sha(TRUTH) == raw['sources'][str(TRUTH.relative_to(ROOT))], 'reference label hash')
        require(detector == raw['detector'], 'different reference detector')
        docs[name] = records
        evidence[name] = dict(file=str(path.relative_to(RUN.parent)), sha=sha(path))
    for arm in arms:
        root = RUN/arm
        for name, options in [(arm, ('stages.json','score7.json','score47.json')),
                              ('draft_'+arm, ('draft-stages.json',))]:
            for item in options:
                path = root/item
                if not path.is_file():
                    continue
                group = read(path)
                records = {w['key']:w for w in group['windows']}
                require(set(RIGHT).issubset(records) and len(records) == len(group['windows']),
                        f'unpaired source {name} {item}')
                if item == 'score47.json':
                    require(len(records) == 47 and group['noncausal'] is False, 'incomplete full candidate')
                if 'detector' in group:
                    require(detector == group['detector'], 'different detectors')
                if name in docs:
                    require(all(records[k][f] == docs[name][k][f] for k in RIGHT for f in
                                ('predictions','vehicle','rgb_sha256')), 'changed stage scores')
                else:
                    docs[name] = records
                    evidence[name] = dict(file=str(path.relative_to(RUN.parent)),sha=sha(path))
            require(name in docs, 'no completed report for '+name)
    return docs, evidence


def picture(k, name, index):
    return OUT/'frames'/f'{k}-{name}-{index}.png'


def movement(original, trial):
    # Boxes are from the 832-wide observed history. Projected x and scale
    # describe the 448-wide target, before clipping or checking occlusion.
    def tracks(record):
        r=record['trace']['shared']['retrieval']
        paths={x['id']:x for x in r['tracking']['proposals']}
        for x in r.get('arrivals',[]):
            paths[x['candidate']]=dict(box=x['box'],**x['path'])
        return paths
    before,after=tracks(original),tracks(trial)
    out=[]
    for key,row in after.items():
        if key in before and all(before[key][f]==row[f] for f in ('centre_x','scale','box')):
            continue
        l,t,r,b=row['box'][:4]
        def project(p):
            return [dict(x=x,width=(r-l)*s) for x,s in zip(p['centre_x'],p['scale'],strict=True)]
        same=key in before and before[key]['box']==row['box']
        out.append(dict(id=key,box=[l,t,r,b],prev=project(before[key]) if same else None,now=project(row)))
    return out


def extra_frame(k, trial, check):
    """Use the additional native exposure only when the selected model read it."""
    packet = trial['trace']['shared']['retrieval']['tracking'].get('half',{})
    if not packet.get('enabled'):
        return None
    path = RUN/'half-input'/f'{k}.json'
    record = read(path)
    data = record['evidence']
    require(packet['source_sha']==sha(path)
            and packet['ids']==data['ids']==[trial['cutoff']-1,trial['cutoff']]
            and packet['times']==data['times'] and data['cutoff_sha']==trial['wide_sha256']
            and packet['times'][0]<packet['times'][1], 'invalid extra exposure')
    older = pixels(path.with_suffix('.npy'), (256,832,3))
    require(sha(path.with_suffix('.npy'))==record['crop_sha'] and
            digest(older)==packet['observed_sha']==data['observed_sha'], 'wrong extra image')
    png(picture(k,'extra',0),older,check)
    return dict(frame=data['ids'][0],ms=(data['times'][1]-data['times'][0])*1000)


def case(k, wide, ref, lab, arms, docs, check):
    target = pixels(JOINT/'truth'/(k+'.npy'))
    original = read(EARLIER/'adaptive'/k/'result.json')
    ids = ref['raw_frame_indices']
    ms = 1000*(np.asarray(ref['timestamps_s'])-ref['timestamps_s'][0])
    require(ids == [ref['cutoff']+2*i for i in range(9)] and abs(ms-100*np.arange(9)).max()<25,
            'unpaired sensor time')
    require(wide['times'][-1] == ref['timestamps_s'][0] and wide['anchor'] == ids[0] == original['cutoff']
            and wide['route'] == original['route'] == lab['route'] == ref['route']
            and digest(target) == lab['digest'] == ref['truth_sha256']
            and digest(target[0]) == original['input_sha256'] and original['steps'] == 4,
            'different cutoff or trip')
    wide_path = WIDE/(k+'.npz')
    require(sha(wide_path)==wide['sha256'], 'wide source drift')
    with np.load(wide_path,allow_pickle=False) as f:
        arr = f['rgb']
        require(arr.shape == (4,256,832,3) and arr.dtype == np.uint8 and digest(arr)==wide['rgb_sha256']
                and f['times'].tolist()==wide['times'] and f['ids'].tolist()==wide['ids']==original['history'][-4:]
                and digest(arr[-1])==original['wide_sha256'] and np.array_equal(arr[-1,:,192:640],target[0]),
                'incorrect 832-wide reference')
        png(picture(k,'wide',0),arr[-1],check)
    real = [[b['xyxy'] for b in frame] for frame in lab['frames']]
    require(len(real)==8, 'unexpected target count')
    for i in range(1,9):
        png(picture(k,'truth',i),target[i],check)
    sources = dict(draft=(ANCHOR/k/'draft.npy',original['draft_sha256']),
                   adaptive=(EARLIER/'adaptive'/k/'rgb.npy',original['rgb_sha256']))
    trajectories,extra={},{}
    for arm in arms:
        root = RUN/arm/k
        meta = read(root/'result.json')
        require(meta['key']==k and meta['arm']==arm and meta['noncausal'] is False and
                meta['driver_sha256']==sha(root/'driver.json') and
                all(meta[n]==original[n] for n in ('cutoff','steps','history','seed','wide_sha256','input_sha256',
                                                    'target_c2w_m')) and
                all(meta['trace'][n]==original['trace'][n] for n in ('camera_hashes','noise_sha256')),
                'different history, pose or noise')
        trajectories[arm]=movement(original,meta)
        extra[arm]=extra_frame(k,meta,check)
        sources[arm] = (root/'rgb.npy',meta['rgb_sha256'])
        sources['draft_'+arm] = (root/'draft.npy',meta['draft_sha256'])
    outputs = {}
    for name,(path,signature) in sources.items():
        clip = pixels(path)
        row = docs[name][k]
        require(digest(clip)==signature==row['rgb_sha256'], 'changed sequence '+str(path))
        require(all(row[n] == docs['adaptive'][k][n] for n in
                    ('route','cutoff','input_sha256','truth_sha256','request_deg')), 'unpaired velocity')
        if name=='draft' or name.startswith('draft_'):
            require(np.array_equal(clip[0],target[0]), 'changed draft cutoff')
        for i in range(1,9):
            png(picture(k,name,i),clip[i],check)
        outputs[name] = detections(row,real,clip,target)
    return dict(route=ref['route'],day=wide['day'],cut=ids[0],targets=ids[1:],ms=ms[1:].round(3).tolist(),
                real=real,request=docs['adaptive'][k]['request_deg'],arms=outputs,
                trajectories=trajectories,extra=extra,wide_sha=wide['sha256'])


def collect(arms, check):
    require(arms and len(set(arms)) == len(arms)
            and all(s not in NAMES and not s.startswith('draft_') and re.fullmatch('[a-zA-Z0-9_-]+', s)
                    for s in arms), 'invalid trial name')
    require(sha(JOINT/'score.json') == FROZEN[JOINT/'score.json'], 'changed joint replay')
    refs = {r['key']: r for r in read(JOINT/'score.json')['curves']['windows']}
    wide = {r['key']: r for r in read(WIDE/'index.json') if r['split']=='replay'}
    labels = read(TRUTH)['windows']
    docs, evidence = take_reports(arms)
    cases = {k:case(k,wide[k],refs[k],labels[k],arms,docs,check) for k in RIGHT}
    require(len({w['route'] for w in cases.values()}) == 4, 'trip count changed')
    counts = [sum(len(w['real'][t]) for w in cases.values()) for t in range(8)]
    require((sum(counts),sum(counts[4:]),counts[7])==(115,60,14),'truth count drift')
    stats={}
    for name in ['adaptive', *arms]:
        src=read(RUN.parent/evidence[name]['file'])
        g=src['groups']['large_right']
        late,end=g['late'],g['end']
        link=src.get('vehicle_delta',{}).get('large_right',{}).get('late_continuity',{})
        identity=src.get('identity',{})
        pool=(identity.get('summary',{}).get('late',{}).get('pooled',{})
              if isinstance(identity,dict) else {})
        links=pool.get('continuous_pairs',link.get('trial'))
        if pool:
            require(pool['real_pairs']==37 and pool['matched_boxes']==late['matched'],'link count')
        if link:
            require(link['trial']==links and link['reference']==37,'inconsistent links')
        stats[name]=dict(late=late['matched'],predicted=late['predicted'],end=end['matched'],
                         strict=end['strict'],continuous=links)
        if name=='adaptive':
            require(stats[name]==dict(late=30,predicted=50,end=7,strict=5,continuous=19),'changed baseline')
        else:
            delta=src.get('vehicle_delta',{})
            for box in delta.get('boxes',[]):
                if box['key'] in cases:
                    s = status(cases[box['key']],name,box['t_ds']-1,box['real_index'])
                    require(s == dict(retained='保留',gained='新增',lost='丢失',absent='仍失配')[box['status']],
                            'box change disagrees with scoring')
    names = dict(NAMES)
    for arm in arms:
        names[arm]='新版生成'
        names['draft_'+arm]='新版草稿'
    return dict(arms=arms,names=names,cases=cases,evidence=evidence,stats=stats,
                labels=sha(TRUTH),records=sha(JOINT/'score.json'))


def status(w, trial, t, j):
    prev = w['arms']['adaptive'][t]['mapping'][j] is not None
    now = w['arms'][trial][t]['mapping'][j] is not None
    return ('保留' if prev else '新增') if now else ('丢失' if prev else '仍失配')


def examples(d):
    """Select one gain and one miss per difficult case, preferring the latest time and largest box."""
    trial = d['arms'][0]
    for key in ('curve-05','curve-07'):
        w = d['cases'][key]
        available = [(t,j) for t in range(4,8) for j in range(len(w['real'][t]))]
        def priority(row):
            t,j = row
            x,y,r,b = w['real'][t][j]
            return (t,(r-x)*(b-y),-j)
        for label in ('新增','仍失配'):
            targets = [row for row in available if status(w,trial,*row) == label]
            use = max(targets or available, key=priority)
            available.remove(use)
            yield key, *use


def sheet(d):
    main = d['arms'][0]
    columns = ('draft', 'draft_'+main, 'adaptive', main, 'truth')
    image = Image.new('RGB', (1850, 1198), '#0c1a26')
    write(image, 28, 43, 'V4   /   转弯时能找回哪些车辆？', 33, INK, bold=True)
    write(image, 1822, 43, main+'    ·    同一位置放大 3 倍    ·    标记与评分使用整帧', 22, ACCENT, right=True)
    for i, arm in enumerate(columns):
        write(image, 28+360*i, 103, d['names'][arm], 22, ACCENT if arm == main else INK, bold=True)
    for r,(key,t,j) in enumerate(examples(d)):
        w = d['cases'][key]
        y = 140+r*230
        label = status(w,main,t,j)
        x1,y1,x2,y2 = w['real'][t][j]
        x0 = min(448-118,max(0,round((x1+x2)/2)-59))
        y0 = min(256-50,max(0,round((y1+y2)/2)-25))
        write(image, 28, y+10, f"{key}    ·    +0.{t+1} 秒    ·    原帧 {w['cut']} → {w['targets'][t]}    ·    实拍框 {j+1}    ·    {label}", 20, INK)
        write(image, 1822, y+10, f'实拍框中心约在横向 {round((x1+x2)/2)} 像素、纵向 {round((y1+y2)/2)} 像素',18,right=True)
        for i, arm in enumerate(columns):
            x = 28+360*i
            with Image.open(picture(key,arm,t+1)) as shot:
                crop = shot.crop((x0,y0,x0+118,y0+50)).resize((354,150),Image.Resampling.NEAREST)
                image.paste(crop,(x,y+30))
            # Ticks on the margins mark the reference centre without changing image pixels.
            pen=ImageDraw.Draw(image)
            centre=round(3*((x1+x2)/2-x0))+x
            pen.line((centre,y+24,centre,y+29),fill=ACCENT,width=3)
            pen.line((centre,y+181,centre,y+187),fill=ACCENT,width=3)
            text = f'实拍框尺寸约 {round(x2-x1)} × {round(y2-y1)} 像素'
            if arm!='truth':
                a=w['arms'][arm][t]
                q=a['iou'][j]
                text=('已匹配' if a['mapping'][j] is not None else '未匹配')
                text+='   ·   交并比 '+format(q,'.3f') if q is not None else '   ·   整帧未检出'
            write(image,x,y+202,text,18,ACCENT if arm==main else MUTED)
    write(image,28,1079,'上下短线对准实拍框的中心列。先看两版草稿，再看生成画面中的车身形状和位置。失配时列出与所有检测框的最大交并比。',21,INK)
    write(image,28,1125,'来源    comma2k19 开发录像    ·    两个大右转的后四帧    ·    各取新增和仍失配示例，优先靠后的时刻。未找到时以该窗其他框替代。',18)
    write(image,28,1166,'YOLOv5s 检测分数至少 0.35。交并比是两框重叠面积除以总覆盖面积。交并比至少 0.50 才能匹配。框编号仅在当前帧有效。',18)
    return image



def movie_frame(data, k, t):
    """Fixed crop per clip, annotations stay outside the images."""
    w=data['cases'][k]
    arm=data['arms'][0]
    image=Image.new('RGB',(1424,944),'#0c1a26')
    write(image,24,38,'V4   /   大右转车辆核验',31,INK,bold=True)
    write(image,390,38,f"{k}   ·   截止原帧 {w['cut']} → 目标原帧 {w['targets'][t]}   ·   请求右转 {w['request'][t]:.2f}°",21)
    write(image,1400,38,f'+0.{t+1} 秒',30,ACCENT,right=True,bold=True)
    left={'curve-01':224,'curve-03':38,'curve-05':0,'curve-07':224,'curve-09':224}[k]
    rows=(('wide','draft','draft_'+arm),('adaptive',arm,'truth'))
    for r,seq in enumerate(rows):
        y=98+310*r
        for i,name in enumerate(seq):
            x=24+464*i
            color=ACCENT if name in (arm,'draft_'+arm) else INK
            write(image,x,y-3,data['names'][name],23,color,bold=True)
            n=len(w['real'][t])
            if name=='wide':
                with Image.open(picture(k,name,0)) as wide:
                    image.paste(wide.resize((448,138),Image.Resampling.LANCZOS),(x,y+77))
                write(image,x,y+43,'832 × 256 像素   ·   固定的历史输入',19)
                write(image,x,y+248,f"原帧 {w['cut']}   ·   与下排未来画面的时间不同",18)
                continue
            with Image.open(picture(k,name,t+1)) as shot:
                image.paste(shot,(x,y+18))
                if r:
                    roi=shot.crop((left,82,left+224,170))
                    image.paste(roi.resize((448,176),Image.Resampling.NEAREST),(x,700))
            text=f'实拍检出 {n} 框'
            if name!='truth':
                a=w['arms'][name][t]
                hits=sum(v is not None for v in a['mapping'])
                text=(f'匹配 {hits}/{n}' if n else '实拍无框')+f"   ·   检出 {len(a['boxes'])} 框"
            write(image,x+448,y-3,text,18,MUTED,right=True)
    write(image,24,910,'底排在同一位置放大 2 倍。先看两版草稿，再对照实拍。',20,INK)
    write(image,1400,910,f'{arm}   ·   comma2k19 开发录像   ·   5 倍慢放   ·   压缩展示，不参与评分',18,right=True)
    return image


def movie(d,check):
    """Write a presentation copy. Reopen all 40 frames and check in source order."""
    path=OUT/'comparison.mp4'
    require(not path.is_symlink(),'linked video')
    order=[(k,i) for k in ('curve-05','curve-07','curve-01','curve-03','curve-09') for i in range(8)]
    shape=(944,1424,3)
    flags=['ffmpeg','-v','error','-nostdin','-threads','1','-filter_threads','1']
    if not check and not path.exists():
        command=[*flags,'-n','-f','rawvideo','-pix_fmt','rgb24','-s','1424x944','-r','2','-i','-',
                 '-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','14','-pix_fmt','yuv420p',
                 '-movflags','+faststart',str(path)]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
            for k,i in order:
                encoder.stdin.write(movie_frame(d,k,i).tobytes())
            encoder.stdin.close()
            require(encoder.wait()==0,'presentation encoding')
    stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=codec_name,width,height,nb_frames,r_frame_rate','-of','json',str(path)]))['streams'][0]
    require(stream==dict(codec_name='h264',width=1424,height=944,nb_frames='40',r_frame_rate='2/1'),'movie format')
    errors=[]
    with subprocess.Popen([*flags,'-i',str(path),'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE) as decoder:
        for k,i in order:
            raw=decoder.stdout.read(int(np.prod(shape)))
            rgb=np.frombuffer(raw,dtype=np.uint8).reshape(shape)
            expected=np.asarray(movie_frame(d,k,i),dtype=np.int16)
            errors.append(float(np.abs(rgb-expected).mean()))
        require(not decoder.stdout.read(1) and decoder.wait()==0 and max(errors)<4,'movie decode or order')
    print('Video',sha(path),'40 display frames, 2 fps, 20 s. Largest presentation RGB MAE',round(max(errors),4))


def build(arms, check):
    require(not any(p.is_symlink() for p in (OUT, OUT/'frames', OUT/'index.html')), 'linked output')
    if not check:
        (OUT/'frames').mkdir(parents=True, exist_ok=True)
    d = collect(arms, check)
    for arm in arms:
        filename='comparison.png' if arm==arms[0] else 'comparison-'+arm+'.png'
        png(OUT/filename,np.asarray(sheet(dict(d,arms=[arm]))),check)
    movie(d,check)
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
        page.locator('canvas').first.click()
        page.wait_for_selector('#widebox[open]')
        require(page.evaluate("$('wideimage').src===pending[0].src && pending[0].naturalWidth===832"),
                'wrong wide image')
        page.wait_for_function("$('extra').hidden || $('extraimage').naturalWidth===832")
        page.click('#close')
        page.locator('#object button').first.click()
        page.wait_for_selector(ready)
        require(page.evaluate('z===4 && show && selected===0'), 'individual focus')
        page.click('#overlay')
        page.keyboard.press('Escape')
        page.locator('#trend g').nth(4).click()
        page.wait_for_selector(ready)
        require(page.evaluate("t===4 && $('trendkey').textContent.includes('+0.5 秒')"), 'trend mismatch')
        page.locator('canvas').nth(2).click()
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
               !pending.every((img,i)=>img.src.endsWith('/'+key+'-'+cols()[i]+'-'+(i?t+1:0)+'.png') &&
                   img.naturalWidth===(i?448:832) &&
                   panels[i].p.dataset.name===cols()[i]) ||
               $('object').querySelectorAll('button').length!==c.real[t].length ||
               !$('shots').querySelector('.metrics').textContent.includes(String(c.cut)))
                throw Error('page pairing '+key+' '+t);
          };
          let n=0;
          for(const a of data.arms){
            $('trial').value=a;$('trial').dispatchEvent(new Event('change'));await wait();
            for(const b of $('windows').children){
              b.click();await wait();
              if(actions().extra[trial()]){
                panels[0].canvas.click();
                await $('extraimage').decode();
                if($('extra').hidden||!$('extraimage').src.endsWith('/'+key+'-extra-0.png')||
                   !$('earlier').textContent.includes(String(actions().cut-1)))throw Error('wrong earlier frame');
                $('close').click();
              }
              for(let i=0;i<8;i++){
                $('rail').children[i].click();await wait();n++;
              }
            }
            for(const action of ['gained','miss','lost']){
              const jump=$('goto').querySelector('[data-action='+action+']');
              if(!jump.disabled){
                jump.click();await wait();
                if(t<4 || selected===null || state(actions(),t,selected)!==(action==='miss'?'absent':action))
                  throw Error('bad box selection');
              }
            }
          }
          $('summary').querySelector('button').click();await wait();
          if(t!==0 || cols()[3]!=='adaptive')throw Error('summary or baseline');
          return n;
        }""")
        require(count == page.locator('#trial option').count()*40, 'skipped frame')
        for width in (360, 480, 600, 710, 900, 930, 1200, 1450, 1910):
            page.set_viewport_size(dict(width=width, height=935))
            require(page.evaluate('document.documentElement.scrollWidth<=innerWidth+1'), f'wide page {width}')
        browser.close()
    require(not errors, errors)
    print(f'Chromium {count} paired times, fixed cutoff and five synchronized displays, '
          'zoom, changed boxes, playback, trends, nine widths. No external requests.')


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
