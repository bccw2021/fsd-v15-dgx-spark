"""Offline QA only. Never import this file in an inference or training module.

The boxes below are Codex estimates from the two recorded RGB strips. The
reviewer knew the two failure cases and headline counts, but traced the boxes
before reading the detector coordinates or generated frame arrays. A second
reader can use the raw grid sheets to challenge any particular estimate.
"""
from pathlib import Path
import argparse, hashlib, io, json, re
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/v3-occlusion-20261214'
EVIDENCE=RUN/'evidence'
JOINT=ROOT/'runs/v2-joint-20261213'
LATE=ROOT/'runs/v3-late-20261214'
OLD=ROOT/'runs/v3-continuity-20261214'
MEM=ROOT/'runs/v3-memory-20261213'
TRUTH=JOINT/'truth'
# Fields per track: visible body extent, estimated at +0.5, +0.6, +0.7, +0.8 s.
# V clear, P partial occlusion, C clipped at image boundary, U too small or blurred
# for reliable classification, - not reviewed/left view. Coordinates xyxy pixels.
REVIEW={
 'curve-05':[
 ('A','红色厢车','VVVV',[(236,102,301,135),(187,100,259,135),(135,99,215,136),(78,98,169,138)]),
 ('B','桥下蓝灰轿车','VVVV',[(314,113,349,130),(275,113,310,130),(238,112,276,130),(201,112,240,130)]),
 ('C','桥下白色车','VVVV',[(380,111,410,130),(344,110,374,129),(310,110,340,129),(277,110,308,129)]),
 ('D','左侧深色轿车','PC--',[(38,106,124,138),(0,105,74,138),None,None]),
 ('E','深色车后方的浅色车','PPC-',[(34,102,99,126),(0,102,54,119),(0,102,27,129),None]),
 ('F','远处偏灰车形','-UUU',[None,(410,119,424,128),(375,118,389,128),(345,118,359,128)]),
 ('G','远处浅色车形','-UUU',[None,(431,119,446,128),(398,118,414,128),(369,118,383,128)]),
 ('H','更远的浅色亮斑','--UU',[None,None,(428,120,440,127),(398,120,409,127)])],
 'curve-07':[
 ('J','近处灰色轿车','VVCC',[(69,109,165,158),(32,111,132,163),(0,114,104,167),(0,113,82,169)]),
 ('K','其后浅灰车','PPPV',[(161,118,183,135),(129,120,158,139),(103,122,132,142),(81,122,111,142)]),
 ('L','对向红车','VVVV',[(187,113,216,135),(160,116,190,137),(137,118,167,139),(118,118,150,140)]),
 ('M','同向白色车','VVVV',[(396,106,419,126),(371,109,394,128),(350,110,373,130),(333,110,355,129)]),
 ('N','深色小车','CC--',[(0,102,67,171),(0,119,26,174),None,None])]}
WIDE=ROOT/'runs/v2-camera-wide-20261213/wide'
HEAD=ROOT/'runs/v2-heading-20261213'
STATES={'V':'轮廓可辨', 'C':'画面边缘裁切','P':'疑似局部遮挡','U':'太小或模糊，身份未定','-':'离开或未审查'}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_text())
def save(name,value,check):
    if isinstance(value,Image.Image):
        fp=io.BytesIO()
        value.save(fp,format='PNG')
        data=fp.getvalue()
    else:
        data=(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    dst=EVIDENCE/name
    if check or dst.exists():
        assert dst.read_bytes()==data, f'changed evidence {name}'
    else:
        dst.write_bytes(data)
    return sha(dst)

def yaw(q,idx,future):
    """Relative quaternion projected onto the right-positive camera plane."""
    u,v=q[idx],q[future]
    w=(u*v).sum(1)
    x,y,z=(u[:,:1]*v[:,1:]-v[:,:1]*u[:,1:]-np.cross(u[:,1:],v[:,1:])).T
    return np.rad2deg(np.arctan2(2*(x*y+w*z), w*w+x*x-y*y-z*z))

def scan(pool,old,segments,raw):
    # Upper bound only. Rejecting irregular timestamps would reduce this pool.
    used={r['day'] for r in pool+old}
    remain=[s for s in segments if s['day'] not in used]
    clips=[]
    for s in remain:
        path=raw/s['folder']/'global_pose/frame_orientations'
        assert sha(path)==s['hashes']['global_pose/frame_orientations']
        q=np.load(path,allow_pickle=False)
        idx=np.arange(60,len(q)-16)
        angle=yaw(q,idx,idx+16)
        assert np.isfinite(angle).all()
        clips.append(dict(folder=s['folder'],role=s['role'],prior=s['previous'],n=len(idx),
                          min_deg=float(angle.min()),max_deg=float(angle.max()),sha=sha(path)))
    right=[]
    for r in pool:
        if r['angle_deg']<13.61:continue
        path=MEM/'vehicles'/(r['key']+'.json')
        w=read(path)
        assert r['split']=='train' and w['ids']==r['target_ids'][1:] and w['stats']['target_sha256']==r['target_sha256']
        late=[len(d) for d in w['detections'][4:]]
        right.append(dict(key=r['key'],folder=r['folder'],date=r['day'],angle_deg=r['angle_deg'],
                          vehicle_counts=late,dense=min(late)>=3,sha=sha(path)))
    matches=[r for r in right if r['dense']]
    assert [r['key'] for r in matches]==['right-01','right-07','right-08','right-09']
    return dict(indexed_segments=len(segments),covered_days=len(used),remaining_segments=len(remain),
                remaining_dates=len({s['day'] for s in remain}),remaining_routes=len({s['route'] for s in remain}),
                candidates=sum(c['n'] for c in clips),min_deg=min(c['min_deg'] for c in clips),
                max_deg=max(c['max_deg'] for c in clips),eligible_13_61=sum(c['max_deg']>=13.61 for c in clips),
                scope='从旧版驾驶清单中排除原 139 窗与 32 训练窗出现的全部日期。按至少 60 原帧历史、16 原帧未来查融合姿态。未筛掉时间跳变，候选计数为上限。只查此清单，未覆盖本机全部录像。仅用于诊断数据缺口。',
                train_rule='32 个已用训练窗口中，实拍右转至少 13.61°，后四帧每帧至少 3 个旧版自动车框。未按候选结果筛选。',
                train_visual_note='按图从左到右为 right-01、07、08、09。01、08、09 来自同一原片。可见大量停车位车辆和前景遮挡。07 以建筑旁车辆为主。没有独立身份、速度与三维遮挡真值。',
                train_large_right=right,dense=len(matches),dense_recordings=len({r['folder'] for r in matches}),
                dense_days=len({r['date'] for r in matches}),clips=clips)

def native(w,geom,raw,truth,segment):
    from V2.atlas_factor.prepare import av,cv2
    base=raw/w['folder']
    t=base/'global_pose/frame_times'
    rot=base/'global_pose/frame_orientations'
    vid=base/'video.hevc'
    assert sha(t)==w['timestamps_sha256'] and sha(vid)==w['video_sha256']
    assert sha(rot)==segment['hashes']['global_pose/frame_orientations']
    q=np.load(rot,allow_pickle=False)
    c=w['anchor']
    ids=np.arange(c,c+17,2)
    stamp=np.load(t,allow_pickle=False).ravel()
    error=(stamp[ids]-stamp[c])*1000.-np.arange(9)*100.
    assert max(abs(error))<25.
    mapping=np.array(geom['native'])@np.linalg.inv(np.array(geom['K']))
    matched=[]
    with av.open(str(vid),format='hevc') as v:
        v.streams.video[0].thread_count=2
        for j,f in enumerate(v.decode(video=0)):
            if j in ids:
                rgb=cv2.warpPerspective(f.to_ndarray(format='rgb24'),mapping,(448,256),
                    flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                assert np.array_equal(rgb,truth[(j-c)//2]),w['key']
                matched.append(j)
            if j>=ids[-1]:break
    assert matched==ids.tolist()
    return dict(folder=w['folder'],recording_sha256=w['video_sha256'],times_sha256=sha(t),pose_sha256=sha(rot),
                frames=matched,timing_error_ms=error.tolist(),max_abs_ms=float(max(abs(error))),
                yaw_deg=yaw(q,np.repeat(c,8),ids[1:]).tolist(),av=av.__version__,opencv=cv2.__version__)

def grid(x):
    out=Image.new('RGB',(448*4,4*104*4),'#FAFAFA')
    for row,tgt in enumerate(x[5:]):
        img=Image.fromarray(tgt[64:168]).resize((448*4,104*4),Image.Resampling.NEAREST)
        d=ImageDraw.Draw(img,'RGBA')
        for i in range(0,448,10):
            d.line([(4*i,0),(4*i,416)],fill=(255,255,255,55))
            d.text((4*i+1,30),str(i),fill='#EDFF5F')
        for j in range(70,160,10):
            d.line([(0,4*(j-64)),(1792,4*(j-64))],fill=(255,255,255,55))
            for i in range(0,448,100):d.text((4*i+3,4*(j-64)+2),str(j),fill='#EDFF5F')
        out.paste(img,(0,row*416))
    return out

def iou(a,b):
    left,top,right,bottom=a
    x,y,r,d=b
    inter=max(0,min(right,r)-max(left,x))*max(0,min(bottom,d)-max(top,y))
    return inter/((right-left)*(bottom-top)+(r-x)*(d-y)-inter)

def probe(annotations,frame):
    out={}
    used=set()
    pairs=sorted((-iou(b['box'],d['xyxy']),b['track'],j) for b in annotations
                 if b['state']!='U' for j,d in enumerate(frame))
    for neg,track,j in pairs:
        if -neg<.5:break
        if j in used or track in out:continue
        out[track]=dict(index=j,iou=-neg,xyxy=frame[j]['xyxy'])
        used.add(j)
    return out

def strip(frames,top=64,bottom=192):
    return Image.fromarray(np.concatenate([np.concatenate(row,1)[top:bottom] for row in zip(*frames)]))

def sheet(arm,frames,cases):
    canvas=Image.new('RGB',(1420,1200),'#0E202E')
    draw=ImageDraw.Draw(canvas)
    def label(x,y,text,size=19,color='#EAF4F8'):
        f=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size,index=2)
        draw.text((x,y),text,font=f,fill=color,anchor='lm')
    label(20,32,'同一行程的两个右转    /    哪些车仍然看得见？',29)
    label(20,76,'每组从上往下看 +0.5 至 +0.8 秒。左图的框由模型查看实拍估计，右两列保留生成画面的原始像素。',18)
    for i,title in enumerate(('实拍 · 模型目视','smooth','本轮  '+arm)):
        label(20+466*i,120,title,22,'#9cedd3')
    colors={'V':'#76ECCC','U':'#A8B6C2','C':'#FFC473','P':'#FC9797'}
    for group,key in enumerate(REVIEW):
        y=148+group*462
        title='看桥下蓝灰车和白车。最右侧几个小框难以辨认。' if group==0 else '看近处灰车、它后方的浅灰车与右方同向白车。'
        label(20,y+14,key+'    '+title,18)
        for t in range(5,9):
            offset=y+38+(t-5)*104
            for i,src in enumerate(('truth','smooth',arm)):
                view=Image.fromarray(frames[src][key][t,82:182])
                if i==0:
                    d=ImageDraw.Draw(view)
                    for b in cases[key]['late'][t-5]['boxes']:
                        l,u,r,v=b['box']
                        color=colors[b['state']]
                        d.rectangle((l,u-82,r-1,v-83),outline=color,width=1)
                        d.text((l,u-95),b['track'],fill=color)
                canvas.paste(view,(20+466*i,offset))
    for i,(state,c) in enumerate(colors.items()):label(20+330*i,1094,STATES[state],18,c)
    label(20,1131,'来源为 comma2k19 同一行程的两段原始视频。各图按相同坐标保留 448 × 100 像素。原始图幅为 448 × 256 像素。',17)
    label(20,1166,'这是模型目视抽查。没有独立人工标注。框只供复核，不用于生成或验收。',17)
    return canvas

def main(arm,check):
    assert re.fullmatch(r'[A-Za-z0-9_]+',arm) and arm not in ('truth','stable','smooth','source','training','grid05','grid07')
    if not check:EVIDENCE.mkdir(parents=True,exist_ok=True)
    geom=read(WIDE/'geometry.json')
    raw=Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/geom['raw_snapshot']/'raw_data'
    pool=read(MEM/'data/index.json')
    old=read(WIDE/'index.json')
    segments=read(HEAD/'segments.json')
    assert len(pool)==32 and len(old)==139
    inventory=scan(pool,old,segments,raw)
    train=[]
    for row in pool:
        if row['key'] not in ('right-01','right-07','right-08','right-09'):continue
        path=MEM/'data'/(row['key']+'.npz')
        assert sha(path)==row['sha256']
        with np.load(path,allow_pickle=False) as a:train.append(a['target'])
    sources={str(path.relative_to(ROOT)):sha(path) for path in [WIDE/'geometry.json',MEM/'data/index.json',
             WIDE/'index.json',HEAD/'segments.json',Path(__file__).resolve()]}
    sources['training.png']=save('training.png',strip(train,bottom=208),check)
    sources['availability.json']=save('availability.json',inventory,check)
    folder={'stable':OLD,'smooth':LATE,arm:RUN}
    boxes={'truth':MEM/'vehicles/truth-boxes.json',**{k:p/'vehicles'/(k+'-boxes.json') for k,p in folder.items()}}
    files={k:read(path) for k,path in boxes.items()}
    for k,path in boxes.items():
        sources[str(path.relative_to(ROOT))]=sha(path)
        assert len(files[k]['windows'])==47 and files[k]['model']['sha256']==files['truth']['model']['sha256']
    frames={name:{} for name in files}
    cases={}
    for key,tracks in REVIEW.items():
        w=next(r for r in old if r['key']==key)
        seg=next(r for r in segments if r['folder']==w['folder'])
        for name in files:
            path=TRUTH/(key+'.npy') if name=='truth' else folder[name]/name/key/'rgb.npy'
            arr=frames[name][key]=np.load(path,allow_pickle=False)
            b=files[name]['windows'][key]
            assert hashlib.sha256(arr.tobytes()).hexdigest()==b['digest'] and w['route']==b['route']
            assert len(b['frames'])==8 and arr.shape==(9,256,448,3)
        truth=frames['truth'][key]
        gd='grid'+key[-2:]+'.png'
        sources[gd]=save(gd,grid(truth),check)
        case=cases[key]=native(w,geom,raw,truth,seg)
        req=read(folder[arm]/arm/key/'driver.json')
        assert req['cutoff_frame']==w['anchor']
        tr=read(folder[arm]/arm/key/'result.json')['trace']
        pose=np.array(tr['target_c2w_m'])
        assert pose.shape==(9,4,4)
        for name,p in folder.items():
            assert tr['target_c2w_m']==read(p/name/key/'result.json')['trace']['target_c2w_m']
        yaw_req=np.rad2deg(np.arctan2(pose[1:,0,2],pose[1:,2,2]))
        case['requested_yaw_deg']=yaw_req.tolist()
        case['optical_axis_shift_px']=(-float(geom['K'][0][0])*np.tan(np.deg2rad(yaw_req-case['yaw_deg']))).tolist()
        case['late']=[]
        with np.load(folder[arm]/arm/key/'masks.npz') as z:
            for t in range(5,9):
                ann=[]
                for code,desc,states,coords in tracks:
                    bbox=coords[t-5]
                    if bbox is None:continue
                    l,u,r,v=bbox
                    assert 0<=l<r<=448 and 0<=u<v<=256
                    ratios={k:float(z[k][t-1,u:v,l:r].mean()) for k in ('outside','void')}
                    ann.append(dict(track=code,name=desc,state=states[t-5],box=bbox,proxy_fraction=ratios))
                results={a:probe(ann,b['windows'][key]['frames'][t-1]) for a,b in files.items()}
                case['late'].append(dict(t_ds=t,boxes=ann,matched=results))
    sources['source.png']=save('source.png',strip(frames['truth'].values()),check)
    sources[arm+'.png']=save(arm+'.png',sheet(arm,frames,cases),check)
    summary={}
    for state in ('V','P','C','VPC'):
        items=[(b,t) for case in cases.values() for t in case['late'] for b in t['boxes'] if b['state'] in state]
        summary[state]=dict(count=len(items),**{name:sum(b['track'] in t['matched'][name] for b,t in items) for name in files})
    report=dict(arm=arm,reference='comma2k19 2018-08-03 同一行程，2 窗。实拍 448×256 像素。框为左上、右下坐标，右下不含。状态由 Codex 在无车框网格上估计。已知道案例及先前计数，目视时没有读取两案检测坐标。没有独立人工标签。',
       states=STATES,method='后四帧只在选中的 V、P、C 框上计算。每帧在各列分别按交并比从高到低一对一匹配，至少 0.50。U 不参与。检测器沿用 YOLOv5s。检测框配上不代表同一车辆。不能与全部 47 窗的召回合并。未送入训练或推理。',
       shift='optical_axis_shift_px 是假设两台相机中心重合且仅有朝向差时，实拍中心射线投向请求相机的水平偏移。正右负左，单位像素。忽略平移、车体运动、滚转和俯仰。没有修正任何评分或生成。proxy_fraction 是原坐标实拍框与请求几何掩码的交叠比例，不是真实遮挡比例。',
       sources_guide='source.png 从左至右为 05、07，从上至下为截止帧到 +0.8 秒，每行 128 像素高。grid05、grid07 为后四帧原始坐标网格。training.png 列说明见 availability.json。',summary=summary,cases=cases,sources=sources)
    save(arm+'.json',report,check)
    print('raw frames 2 × 9 verified',summary)
    for k,v in cases.items():
        print(k,v['optical_axis_shift_px'][-1],{a:list(m) for a,m in v['late'][-1]['matched'].items()})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm')
    parser.add_argument('--check',action='store_true')
    opts=parser.parse_args()
    main(opts.arm,opts.check)
