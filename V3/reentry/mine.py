"""Offline candidate mining. No generated frames, weights or driving predictions are read.

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12-15 python3 -B -m V3.reentry.mine
Use --check to re-decode and verify all archived arrays, labels and summaries.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys
import zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from V2.atlas_factor.prepare import av, cv2, ROOT, read, sha
from V3.occlusion.evidence import yaw
from V3.memory.vehicle_detector import Detector

WIDE = ROOT/'runs/v2-camera-wide-20261213/wide'
SEG = ROOT/'runs/v2-heading-20261213/segments.json'
TRAIN = ROOT/'runs/v3-memory-20261213/data/index.json'
OUT = ROOT/'runs/v3-reentry-20261214/mining'
G = read(WIDE/'geometry.json')
RAW = Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/G['raw_snapshot']/'raw_data'
NAV = Path.home()/'PhysicalAI-Autonomous-Vehicles'
CAM = 'camera_front_wide_120fov'
BIG = 13.61
ROT = 'global_pose/frame_orientations'
CLOCK = 'global_pose/frame_times'
CHECK = False


def store(name, data):
    path = OUT/name
    if isinstance(data, Image.Image):
        tmp = io.BytesIO()
        data.save(tmp, format='PNG')
        data = tmp.getvalue()
    else:
        data = (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n').encode()
    if CHECK or path.exists():
        assert path.read_bytes() == data, name
    else:
        path.write_bytes(data)
    return sha(path)


def comma():
    """Use the same 3 s of history and +/-9 ms limit as V3.memory.data."""
    segs = read(SEG)
    prev = read(WIDE/'index.json') + read(TRAIN)
    days = {w['day'] for w in prev}
    block = {w['day'] for w in prev if w['split'] != 'train'}
    known = {s['folder'] for s in segs}
    files = {str(p.parent.relative_to(RAW)) for p in RAW.glob('*/*/*/video.hevc') if p.is_file()}
    assert known.issubset(files)
    roles = {s['route']: (s['role'], s['previous']) for s in segs}
    assert all(roles[s['route']] == (s['role'], s['previous']) for s in segs)
    train = [s for s in segs if s['role'] == s['previous'] == 'train' and s['day'] not in block]
    extra = []
    for folder in sorted(files-known):
        route = folder.split('/')[1]
        role, prior = roles.get(route, ('unknown','unknown'))
        extra.append(dict(folder=folder, route=route, day=route.split('|')[1][:10],
                          role=role, previous=prior))
    rows, audit, outputs = [], [], []
    for ix, s in enumerate(extra+train):
        outside = ix < len(extra)
        folder = s['folder']
        path = RAW/folder
        q = np.load(path/ROT, allow_pickle=False)
        ts = np.load(path/CLOCK, allow_pickle=False).ravel()
        if not outside:
            assert all(sha(path/k) == s['hashes'][k] for k in (ROT, CLOCK))
        assert q.shape == (len(ts), 4)
        a = np.arange(60, len(ts)-16)
        degrees = yaw(q,a,a+16)
        assert np.isfinite(degrees).all()
        allowed = np.ones(len(a), bool)
        for prev_win in prev:
            if prev_win['folder'] == folder:
                allowed &= abs(a-prev_win['anchor']) > 76
        max_new = float(degrees[allowed].max()) if allowed.any() else None
        if outside:
            audit.append(dict(**s, new_date=s['day'] not in days,
                              peak_deg=float(degrees.max()), n=len(a),
                              timestamps_sha256=sha(path/CLOCK), orientation_sha256=sha(path/ROT),
                              video_bytes=(path/'video.hevc').stat().st_size))
        if outside and (s['day'] in days or s['role']!='train' or s['previous']!='train'):
            continue
        if max_new is None or max_new < (3 if outside else 8):
            continue
        # Independent of detections. Choose one clock-verified peak per eligible segment.
        for i in np.argsort(-degrees):
            if not allowed[i] or degrees[i] < (3 if outside else 8):
                continue
            j = int(a[i])
            local = np.arange(j-60,j+17)
            if not (np.abs(np.linalg.norm(q[local],axis=1)-1)<.01).all():
                continue
            err = np.max(np.abs(ts[local]-ts[j]-(local-j)/20))
            if not np.isfinite(err) or err >= .009:
                continue
            rows.append((s,j,ts,q,outside,float(degrees[i]),float(err)))
            break
    meta = dict(videos=len(files), old_segments=len(segs), extra_segments=len(extra),
                new_extra_segments=sum(r['new_date'] for r in audit),
                extra_routes=len({r['route'] for r in audit}),
                extra_new_routes=len({r['route'] for r in audit if r['new_date']}),
                extra_new_dates=sorted({r['day'] for r in audit if r['new_date']}),
                extra_peak_deg=max(r['peak_deg'] for r in audit),
                extra_eligible=sum(r['peak_deg']>=BIG for r in audit),
                extra_route_already_indexed=sum(r['route'] in roles for r in audit),
                train_segments=len(train), train_large_right=sum(a>=BIG for *_,a,e in rows),
                extra=audit)
    for rank,(s,j,t,q,outside,angle,err) in enumerate(sorted(rows,key=lambda a:-a[5])):
        inds = np.arange(j-6,j+17,2)
        video = RAW/s['folder']/'video.hevc'
        video_hash = sha(video)
        assert video_hash not in {w['video_sha256'] for w in prev if w['split']!='train'}
        assert all(abs(w['anchor']-j)>76 for w in prev if w['video_sha256']==video_hash)
        angles = yaw(q,np.repeat(j,8),inds[4:])
        entry = dict(key=f'c{rank:02d}',dataset='comma2k19',folder=s['folder'],
                     route=s['route'],day=s['day'],role=s['role'],previous=s['previous'],
                     outside=outside,anchor=j,ids=inds[:4].tolist(),target_ids=inds[3:].tolist(),
                     times=t[inds[:4]].tolist(),target_times=t[inds[3:]].tolist(),
                     real_yaw_right_deg=angles.tolist(),angle_deg=angle,max_error_ms=err*1000,
                     video_sha256=video_hash,orientation_sha256=sha(video.parent/ROT),
                     timestamps_sha256=sha(video.parent/CLOCK))
        outputs.append((entry,video,None))
    return outputs,meta


def orientation(q):
    x,y,z,w = (q/np.linalg.norm(q,axis=-1,keepdims=True)).T
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                     2*(y*x+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                     2*(z*x-y*w),2*(z*y+x*w),1-2*(x*x+y*y)],-1).reshape((-1,3,3))


def physical():
    # This host already contains PyArrow inside an unrelated venv. Never install extra software.
    sys.path.append(str(Path.home()/'alpamayo/.venv/lib/python3.12/site-packages'))
    import pyarrow
    import pyarrow.parquet as pq
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)

    def table(p,**kw):
        return pq.read_table(p,use_threads=False,**kw)
    def cal(k,col):
        rows = table(NAV/f'calibration/{k}/{k}.chunk_0000.parquet').to_pylist()
        return {r['clip_id']: r for r in rows if r[col] == CAM}
    intrinsics = cal('camera_intrinsics','camera_name')
    extrinsics = cal('sensor_extrinsics','sensor_name')
    frames = NAV/'camera'/CAM/f'{CAM}.chunk_0000'
    index = table(NAV/'clip_index.parquet',filters=[('chunk','=',0)]).to_pylist()
    clips = sorted(r['clip_id'] for r in index if r['clip_is_valid'] and r['split']=='train')
    zip_path = NAV/'labels/egomotion/egomotion.chunk_0000.zip'
    rows, audit = [], []
    with zipfile.ZipFile(zip_path) as z:
        for clip in clips:
            ego = z.read(f'{clip}.egomotion.parquet')
            e = table(io.BytesIO(ego))
            path = frames/f'{clip}.{CAM}.timestamps.parquet'
            t = table(path)
            ts = t['timestamp'].to_numpy()
            assert np.array_equal(t['frame_index'].to_numpy(), np.arange(len(ts)))
            fields = ['qx','qy','qz','qw']
            q = np.stack([e[k].to_numpy() for k in fields],1)
            track = e['timestamp'].to_numpy()
            # The pose file can extend far beyond the video. Never select outside front video times.
            assert (np.diff(track)>0).all() and (np.diff(ts)>0).all()
            assert np.isfinite(q).all() and np.max(np.abs(np.linalg.norm(q,axis=-1)-1)) < .01
            i = track.searchsorted(ts,side='right').clip(1,len(track)-1)
            gap = track[i]-track[i-1]
            good = (gap<=20000)&(ts>=track[0])&(ts<=track[-1])
            u = ((ts-track[i-1])/gap)[:,None]
            align = np.where((q[i-1]*q[i]).sum(-1,keepdims=True)<0,-1.,1.)
            R = orientation((1-u)*q[i-1]+u*q[i]*align)
            rc = orientation(np.array([extrinsics[clip][k] for k in fields]))[0]
            assert rc[0,2]>.95 and rc[1,0]<-.95
            rot = R @ rc
            a = np.arange(90,len(ts)-24)
            def camera_yaw(inds, future):
                uv = np.einsum('ijk,ij->ik',rot[inds],rot[future,:,2])
                return np.rad2deg(np.arctan2(uv[:,0],uv[:,2]))
            degrees = camera_yaw(a,a+24)
            frames_ix = a[:,None]+np.arange(-90,25)
            error = np.max(abs(ts[frames_ix]-ts[a,None]-np.arange(-90,25)*1e6/30),1)
            ok = good[frames_ix].all(1)&(error<9000)&(degrees>=BIG)
            audit.append(dict(clip_id=clip,n=len(a),eligible=int(ok.sum()),
                              peak_deg=float(degrees.max()),timestamps_sha256=sha(path),
                              orientation_sha256=hashlib.sha256(ego).hexdigest()))
            if not ok.any(): continue
            p = np.argmax(np.where(ok,degrees,-np.inf))
            j = int(a[p])
            ids = np.arange(j-9,j+25,3)
            angles = camera_yaw(np.repeat(j,8),ids[4:])
            rig = R[j].T@R[j+24,:,0]
            rig_angle = float(np.rad2deg(np.arctan2(-rig[1],rig[0])))
            assert abs(rig_angle-angles[-1]) < 1
            video = frames/f'{clip}.{CAM}.mp4'
            entry = dict(dataset='PhysicalAI-Autonomous-Vehicles',clip_id=clip,day=None,route=None,
                         role='train',anchor=j,ids=ids[:4].tolist(),target_ids=ids[3:].tolist(),
                         times=(ts[ids[:4]]/1e6).tolist(),target_times=(ts[ids[3:]]/1e6).tolist(),
                         real_yaw_right_deg=angles.tolist(),angle_deg=float(angles[-1]),
                         rig_angle_deg=rig_angle,max_error_ms=error[p]/1000,
                         max_pose_gap_ms=float(gap[frames_ix[p]].max()/1000),
                         video_sha256=sha(video),orientation_sha256=audit[-1]['orientation_sha256'],
                         timestamps_sha256=audit[-1]['timestamps_sha256'],
                         intrinsics=intrinsics[clip],extrinsics=extrinsics[clip])
            rows.append((entry,video,intrinsics[clip]))
    rows.sort(key=lambda w:-w[0]['angle_deg'])
    for k,(d,_,_) in enumerate(rows):
        d['key']=f'p{k:02d}'
    return rows,dict(pyarrow=pyarrow.__version__,train_valid=len(clips),large_right=len(rows),
                     ego_sha256=sha(zip_path),clips=audit)


def mapper(cal):
    if cal is None:
        return lambda rgb:cv2.warpPerspective(rgb,np.asarray(G['matrix']),(832,256),
                             flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    # F-theta: radius (pixels) = sum_i fw_poly_i * theta**i, theta in radians.
    x,y = np.meshgrid(np.arange(832),np.arange(256))
    K = G['Kwide']
    u,v = (x-K[0][2])/K[0][0], (y-K[1][2])/K[1][1]
    r = np.hypot(u,v)
    angle = np.arctan(r)
    dist = np.polynomial.polynomial.polyval(angle,[cal[f'fw_poly_{j}'] for j in range(5)])
    inv = np.polynomial.polynomial.polyval(dist,[cal[f'bw_poly_{j}'] for j in range(5)])
    assert np.max(abs(inv-angle)) < .001
    mx,my = (u*dist/r+cal['cx']).astype('f'), (v*dist/r+cal['cy']).astype('f')
    assert mx.min()>=0 and my.min()>=0 and mx.max()<cal['width']-1 and my.max()<cal['height']-1
    return lambda rgb:cv2.remap(rgb,mx,my,cv2.INTER_LINEAR)


def decode(entry,path,cal):
    warp = mapper(cal)
    ids = entry['ids'] + entry['target_ids'][1:]
    frames = []
    with av.open(str(path),format=None if cal else 'hevc') as stream:
        v = stream.streams.video[0]
        v.thread_count = 2
        for j,frame in enumerate(stream.decode(video=0)):
            if j not in ids:continue
            assert (frame.width,frame.height) == ((cal['width'],cal['height']) if cal else (1164,874))
            if cal:
                assert abs(float(frame.time)*30-j)<.01
            frames.append(warp(frame.to_ndarray(format='rgb24')))
            if j>=ids[-1]:break
    assert len(frames)==len(ids)
    wide = np.stack(frames[:4])
    future = np.stack(frames[3:])[:,:,192:640].copy()
    arrays=dict(wide=wide,history=wide[:,:,192:640].copy(),target=future,
                ids=entry['ids'],target_ids=entry['target_ids'],times=entry['times'],
                target_times=entry['target_times'],K=G['K'])
    assert np.array_equal(arrays['history'][-1],future[0])
    out = OUT/(entry['key']+'.npz')
    if CHECK or out.exists():
        with np.load(out,allow_pickle=False) as f:
            assert set(f.files)==set(arrays) and all(np.array_equal(f[k],a) for k,a in arrays.items())
    else:
        np.savez(out,**arrays)
    entry.update(sha256=sha(out),rgb_sha256=hashlib.sha256(wide).hexdigest(),
                 target_sha256=hashlib.sha256(future).hexdigest())
    return future


def sheet(rows):
    canvas=Image.new('RGB',(448*3,132*len(rows)),'#123')
    d=ImageDraw.Draw(canvas)
    for i,(r,frames) in enumerate(rows):
        for col,h in enumerate((0,5,8)):
            canvas.paste(Image.fromarray(frames[h][60:192]),(448*col,132*i))
        d.text((2,132*i),r['key']+' '+str(round(r['angle_deg'],1))+' deg',fill='#FA4')
    return canvas


# Post-hoc viewing notes only. No automatic inference of vehicle identity from a detector miss.
NOTES = {
    'p00':'黑色 SUV 在截止宽图右侧可见。它后来进入中央视野。背景停车位贡献了很多车框。',
    'p02':'深色 SUV 从画面右侧进入。电杆挡住一部分车身。只看中央画面会漏掉截止宽图的车身边缘。',
    'p06':'银车从右向左移动。后方红车露出部分车身。无法仅靠这些帧证明它曾被完全挡住。',
    'p07':'皮卡横穿画面。+0.7 秒只剩左边缘的车尾。+0.8 秒它已离开中央画面，不应强留。',
    'c09':'留意近处灰车的右侧。后方浅色车的轮廓逐渐变完整。这个窗口只有中等右转。'
}


def review():
    rows = read(OUT/'index.json')
    by_key = {r['key']:r for r in rows}
    files = read(OUT/'summary.json')['files']
    assert all(sha(OUT/k)==v for k,v in files.items())
    for r in rows:
        assert sha(OUT/(r['key']+'.npz')) == r['sha256']
    comma_rows = [r for r in rows if r['dataset']=='comma2k19']
    external = [r for r in rows if r['dataset']=='PhysicalAI-Autonomous-Vehicles']
    assert all(r['angle_deg']>=BIG for r in external)
    canvas = Image.new('RGB',(1808,1740),'#10212E')
    draw = ImageDraw.Draw(canvas)
    def label(x,y,s,size=22,ink='#ECF5FA'):
        font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size,index=2)
        draw.text((x,y),s,fill=ink,font=font,anchor='lm')
    label(28,40,'实拍核查    /    进入视野、局部遮挡与正常出画',32)
    label(28,96,'截止宽图  •  两条黄线之间是中央视野')
    label(884,96,'实拍  +0.5 秒')
    label(1356,96,'实拍  +0.8 秒')
    for i,(key,note) in enumerate(NOTES.items()):
        y=123+i*311
        with np.load(OUT/(key+'.npz')) as a:
            canvas.paste(Image.fromarray(a['wide'][-1]),(28,y))
            for x in (192,640):
                draw.line((28+x,y,28+x,y+255),fill='#FFE060',width=2)
            for j,t in enumerate([5,8]):
                canvas.paste(Image.fromarray(a['target'][t]),(884+472*j,y))
        label(28,y+279,key+'    右转 %.2f°'%by_key[key]['angle_deg'],21,'#FFE060')
        label(241,y+279,note,21)
    label(28,1703,'来源为 PhysicalAI 前视训练片段（p）和 comma2k19 训练行程（c）。取 5 个窗口。角度为截止到 +0.8 秒的相机右转角。目视说明不提供身份真值。',20)
    preview = store('visibility.png',canvas)
    audit=dict(
        archive='离线实拍候选。未投入训练或推理。未加入固定 47 窗。无独立身份或完整遮挡后重现标签。',
        command=__doc__.strip(), script_sha256=sha(Path(__file__)),
        files_sha256=sha(OUT/'summary.json'), figure_sha256=preview,
        source=dict(comma=str(RAW),physical=str(NAV),camera=CAM,
                    metadata={str(f.relative_to(NAV)):sha(f) for f in [NAV/'README.md', NAV/'clip_index.parquet',
                    NAV/'calibration/camera_intrinsics/camera_intrinsics.chunk_0000.parquet',
                    NAV/'calibration/sensor_extrinsics/sensor_extrinsics.chunk_0000.parquet']}),
        comma='旧清单 1986 段。另查 49 段。它们对应的 5 条行程均已出现在旧清单。2 个日期没进入宽图 139 窗和原训练 32 窗。新段右转峰值是未筛时间跳变的上限。角色继承同行程。仅从新日期的训练片段补查至少 3° 右转。无满足时间要求的此类新窗。原清单只用训练行程。排除非训练日期及与旧窗历史或未来重合的帧。每段保留 1 个至少 8° 且角度最大的窗口。',
        physical='只用 chunk_0000 中标为有效训练的 100 个片段。取前视 30 Hz。只在视频范围内，用姿态四元数的归一化线性插值与相机外参求相机方向。姿态采样间隔上限 20 毫秒。用车身前向独立检查符号，仍共用同一姿态源。用前向多项式把相机射线映到原视频像素。每段最多保留 1 个至少 13.61° 且角度最大的窗口。记录仅给片段相对时间，未确认日期和完整行程。无适配现有驾驶头的历史 CAN 输入。不可直接混入原训练或作为独立测试。',
        pairing='从截止前 3 秒至未来 0.8 秒逐原帧检查时钟，误差小于 9 毫秒。只归档最后 4 帧历史及截止到未来 8 帧的实拍标签，每隔 0.1 秒。NPZ 中 wide 为 832×256 历史宽图。history 为中央 448×256。target[0] 等于最后 1 帧中央历史。target[1:9] 仅作监督标签。未来转角仅用来筛样。',
        detector='CPU YOLOv5s，原有阈值。逐帧检测中央实拍。后四帧每帧至少 3 框称为多车。包含停放车辆。框数不等于运动车数或遮挡证据。每行总览图从左到右为截止、+0.5 秒、+0.8 秒实拍中间 132 行。可从 NPZ 查看完整画面。',
        comma_dates=len({r['day'] for r in comma_rows}),comma_routes=len({r['route'] for r in comma_rows}),
        comma_dense=[r['key'] for r in comma_rows if r['dense']],
        physical_dense=[r['key'] for r in external if r['dense']],
        physical_max_error_ms=max(r['max_error_ms'] for r in external),
        review='Codex 查看实拍后挑选案例。检视者知道检测数量。未做盲法人工复核。选出的 5 窗只说明可见性，不估计总体占比。',
        notes=NOTES)
    store('visibility.json',audit)
    print('verified',len(rows),'stored RGB pairs and visual examples')


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    c,cm = comma()
    p,pm = physical()
    print('candidates',len(c),len(p),flush=True)
    store('comma.json',cm)
    store('physical.json',pm)
    detector = Detector(threads=2)
    rows,detail = [],{}
    for group in (c,p):
        samples=[]
        for entry,video,cal in group:
            frames=decode(entry,video,cal)
            detections=[detector(f) for f in frames]
            detail[entry['key']]=detections
            late=list(map(len,detections[5:]))
            entry.update(late=late,dense=min(late)>=3)
            print(entry['key'],round(entry['angle_deg'],2),late,flush=True)
            rows.append(entry)
            samples.append((entry,frames))
        for j in range(0,len(samples),8):
            store(samples[j][0]['key']+'.png',sheet(samples[j:j+8]))
    assert len({r['video_sha256'] for r in rows})==len(rows)
    store('detections.json',dict(detector=detector.info,frames=detail))
    store('index.json',rows)
    print('dense',[(r['key'],round(r['angle_deg'],1)) for r in rows if r['dense']])
    store('summary.json',dict(sources={str(f.relative_to(ROOT)):sha(f) for f in
          (SEG,TRAIN,WIDE/'index.json',WIDE/'geometry.json',ROOT/'V3/memory/vehicle_detector.py',
           ROOT/'V3/occlusion/evidence.py')},opencv=cv2.__version__,av=av.__version__,
          comma_candidates=len(c),comma_dense=sum(r[0]['dense'] for r in c),
          physical_candidates=len(p),physical_dense=sum(r[0]['dense'] for r in p),
          files={f.name:sha(f) for f in sorted(OUT.iterdir()) if f.suffix in ('.json','.png') and
                 f.name in ('index.json','detections.json','comma.json','physical.json','c00.png','c08.png','p00.png','p08.png')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--review-only',action='store_true',help='verify stored files without decoding again')
    args=parser.parse_args()
    CHECK=args.check
    if not args.review_only:
        main()
    review()
