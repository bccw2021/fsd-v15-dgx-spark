"""NONCAUSAL camera-retake diagnostics. Never import in forecasting or training.
Generate: python3 -B -m V3.official.source
Verify:   python3 -B -m V3.official.source --check
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import io
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from V2.atlas_factor.prepare import av, cv2, sha, read, ROOT

OUT=ROOT/'runs/v3-official-20261214/observed'
WIDE=ROOT/'runs/v2-camera-wide-20261213/wide'
ANCHOR=ROOT/'runs/v3-reentry-20261214/anchor'
TRUTH=ROOT/'runs/v2-joint-20261213/truth'
GEOM=read(WIDE/'geometry.json')
RAW=Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/GEOM['raw_snapshot']/'raw_data'
NATIVE=np.array(GEOM['native'])
K=np.array(GEOM['K'])
SX,SY=832/448,480/256
KH=np.array([[SX,0,(SX-1)/2],[0,SY,(SY-1)/2],[0,0,1.]])@K

def store(path,value,check):
    if isinstance(value,np.ndarray):
        stream=io.BytesIO()
        np.save(stream,value,allow_pickle=False)
        encoded=stream.getvalue()
    else:
        encoded=(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    if check or path.exists():
        assert path.read_bytes()==encoded,path
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as temp:
            temp.write(encoded)
        os.replace(temp.name,path)
    return hashlib.sha256(encoded).hexdigest()

def rotation(deg):
    return cv2.Rodrigues(np.array([0.,np.deg2rad(deg),0.]))[0]

def overlap(deg):
    # Independently turn target pixel bearings back into retake pixels.
    y,x=np.indices((256,448))
    a=(x-K[0,2])/K[0,0]
    b=(y-K[1,2])/K[1,1]
    c,s=np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))
    den=a*s+c
    u=(a*c-s)/den*K[0,0]+K[0,2]
    v=b/den*K[1,1]+K[1,2]
    return (den>0)&(u>=-1e-8)&(v>=-1e-8)&(u<=447+1e-8)&(v<=255+1e-8)

def crop(frame,deg,intr,w,h):
    proj=NATIVE@rotation(deg)@np.linalg.inv(intr)
    corners=proj@np.array([[0,w-1,w-1,0],[0,0,h-1,h-1],[1]*4])
    uv=corners[:2]/corners[2:]
    assert np.all(uv>=0) and np.max(uv[0])<=frame.shape[1]-1 and np.max(uv[1])<=frame.shape[0]-1
    return cv2.warpPerspective(frame,proj,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)

def build(row,window,check):
    key=row['key']
    folder=RAW/row['folder']
    video=folder/'video.hevc'
    clock=folder/'global_pose/frame_times'
    assert row['split']=='replay' and row['anchor']==window['cutoff']
    assert sha(video)==row['video_sha256'] and sha(clock)==row['timestamps_sha256']
    ids=row['anchor']+np.arange(0,17,2)
    ts=np.load(clock,allow_pickle=False).ravel()[ids]
    dt=ts-ts[0]
    error=(dt-np.arange(9)/10.)*1000
    assert np.all(np.diff(ts)>0) and np.max(np.abs(error))<25
    angles=np.linspace(0.,-np.sign(window['request_deg'][-1])*8.,9)
    seen=[]; ordered=[]; shifted=[]; high=[]
    with av.open(str(video),format='hevc') as container:
        container.streams.video[0].thread_count=2
        for j,f in enumerate(container.decode(video=0)):
            if j==ids[len(seen)]:
                im=f.to_ndarray(format='rgb24')
                assert im.shape==(874,1164,3)
                angle=angles[len(seen)]
                ordered.append(crop(im,0.,K,448,256))
                shifted.append(crop(im,angle,K,448,256))
                high.append(crop(im,angle,KH,832,480))
                seen.append(j)
                if len(seen)==9:break
    assert seen==ids.tolist()
    real=np.stack(ordered)
    assert np.array_equal(real,np.load(TRUTH/(key+'.npy'),allow_pickle=False))
    assert np.array_equal(real[0],shifted[0]) and np.array_equal(real[0],np.load(ANCHOR/key/'input.npy'))
    dest=OUT/key
    arrays=dict(real=real,retake=np.stack(shifted),high=np.stack(high),yaw=angles)
    files={k+'.npy':store(dest/(k+'.npy'),v,check) for k,v in arrays.items()}
    record=dict(key=key,noncausal=True,route=row['route'],folder=row['folder'],cutoff=row['anchor'],
                purpose='同相机同时间重拍诊断。包含未来实拍。严禁进入预测和训练。',
                source_video_sha256=sha(video),clock_sha256=sha(clock),truth_file_sha256=sha(TRUTH/(key+'.npy')),
                frames=seen,times_s=ts.tolist(),time_errors_ms=error.tolist(),
                source_yaw_right_deg=angles.tolist(),request_yaw_deg=window['request_deg'],
                real_K=K.tolist(),retake_K=K.tolist(),high_K=KH.tolist(),native_K=NATIVE.tolist(),
                overlap_definition='目标像素中心映回 448×256 的源图，要求落在中心坐标范围内',
                overlap_pixels=[int(overlap(a).sum()) for a in angles],target_pixels=448*256,
                file_sha256=files,rgb_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays.items()},
                av=av.__version__,opencv=cv2.__version__,numpy=np.__version__)
    store(dest/'record.json',record,check)
    print(key,seen,angles[-1],max(abs(error)),flush=True)

def templates(keys,check):
    """Apply the pinned target-trajectory functions on CPU, not the GPU model.

    OpenCV supplies the two SO(3) conversions in place of SciPy on this host.
    """
    root=ROOT/'source/FlashRender-official'
    script=root/'flashrender_utils/model_utils.py'
    cameras=root/'dataset/camera_extrinsics.json'
    pin=read(ROOT/'V3/vendor/upstream.json')
    assert sha(script)==pin['files']['model_utils.py']['sha256']
    assert sha(cameras)=='02992636a7350e00b7024fb98ac7e88bed60a315b81cd728bb50d11d2dca815c'
    def axis(m):
        return cv2.Rodrigues(m)[0].ravel()
    class Rotation:
        @staticmethod
        def from_matrix(m):
            return SimpleNamespace(as_rotvec=lambda:axis(m))
        @staticmethod
        def from_rotvec(v):
            return SimpleNamespace(as_matrix=lambda:cv2.Rodrigues(v)[0])
    names={'parse_matrix','_build_traj_opencv_c2w','_rel_rotvec_and_local_trans',
           '_resample','make_camera_trajectory'}
    tree=ast.parse(script.read_text())
    tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    assert len(tree.body)==len(names)
    scope=dict(np=np,json=json,R=Rotation)
    exec(compile(tree,str(script),'exec'),scope)
    def measure(p):
        assert np.allclose(p[0],np.eye(4),atol=1e-7)
        return dict(frames=len(p),end_displacement_m=float(np.linalg.norm(p[-1,:3,3])),
                    end_rotation_deg=float(np.degrees(np.linalg.norm(axis(p[-1,:3,:3])))),
                    end_yaw_right_deg=float(np.degrees(np.arctan2(p[-1,0,2],p[-1,2,2]))),
                    max_step_m=float(np.linalg.norm(np.diff(p[:,:3,3],axis=0),axis=1).max()),
                    end_c2w=p[-1].tolist())
    def stats(cases):
        return {field:dict(zip(('min','median','max'),
                  np.quantile([d[field] for d in cases],[0,.5,1]).tolist()))
                for field in ('end_displacement_m','end_rotation_deg','end_yaw_right_deg','max_step_m')}
    cases={}
    for n in (9,81):
        cases[n]={}
        for camera in range(1,11):
            cfg=SimpleNamespace(eval=SimpleNamespace(camera_path=cameras,cam_type=camera,cam_speed=1))
            cases[n][camera]=measure(scope['make_camera_trajectory'](cfg,n))
    active=set(read(ANCHOR/'metrics.json')['groups']['large']['keys'])
    requests={}
    for key in keys:
        data=read(ANCHOR/key/'result.json')['trace']
        assert data['source_c2w_m']==data['target_c2w_m']
        requests[key]=measure(np.array(data['target_c2w_m']))
    assert len(requests)==47 and len(active)==7
    info=dict(commit=pin['commit'],camera_sha256=sha(cameras),official_script_sha256=sha(script),
              opencv=cv2.__version__,cam_speed=1.0,
              method='固定源码的五个相机函数。环境未用 SciPy，改由 OpenCV Rodrigues 做旋转向量和矩阵互换。',
              convention='米，度。旋转取末帧相对首帧的三维总转角大小。右正偏航独立记录。原模板插值每步增量，改变帧数会改变总量。',
              limits='模板仅示例，不是训练分布边界。V3 来自预测请求，不是实际车辆真值。未用模板替换请求。',
              templates=cases,template_statistics={n:stats(list(group.values())) for n,group in cases.items()},
              anchor_requests=requests,anchor_all=stats(list(requests.values())),
              anchor_large=stats([v for k,v in requests.items() if k in active]))
    store(OUT/'templates.json',info,check)
    print('templates',info['template_statistics'],'V3',info['anchor_all'],flush=True)

def main(check):
    m=read(ANCHOR/'metrics.json')
    keys=m['groups']['large']['keys']
    rows={r['key']:r for r in read(WIDE/'index.json') if r['split']=='replay'}
    windows={w['key']:w for w in m['windows']}
    assert len(keys)==7 and len(rows)==len(windows)==47
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda k:build(rows[k],windows[k],check),keys))
    templates(m['keys'],check)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    main(parser.parse_args().check)
