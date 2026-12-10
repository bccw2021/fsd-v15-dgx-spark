"""Offline labels only. Do not import this module into a future predictor."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
from V2.atlas_factor.prepare import ROOT, OUT as PREV, K, NATIVE, av, cv2, read, sha, verify
from V2.atlas_views.geometry import path as horizon
from scripts.prepare_comma_pilot import camera_from_ecef

OUT = ROOT/'runs/v2-atlas-memory-20261209/motion'
PRIOR = PREV/'inputs/manifest.json'
GROUPS = dict(train=('n00','n03','n06','n09','n12','n15'),
              validation=('f0','f1','p110','p244'), dev=('day','night'))
ROLES = {k:s for s,keys in GROUPS.items() for k in keys}
# Convert camera [right,down,forward] to device [forward,right,down].
P = np.eye(3)[[2,0,1]]
DT = np.arange(61)/10.
INDEX = np.arange(61)*2
SCALE = 0.01
TARGETS = {k:horizon('orbit_'+k,61) for k in ('left','right')}
COORDS = ('frame_times','frame_positions','frame_orientations')
FIELDS = ('video.hevc', *('global_pose/'+name for name in COORDS))


def relative(x, basis, ids):
    """OpenCV c2w matrices in metres, relative to the cutoff camera."""
    d0 = basis[ids[0]]
    T = np.tile(np.eye(4),(len(ids),1,1))
    T[:,:3,:3] = P.T@d0@basis[ids].transpose(0,2,1)@P
    T[:,:3,3] = (x[ids]-x[ids[0]])@d0.T@P
    return T


def differences(R,t,goal):
    tr = (R*goal[...,:3,:3]).sum((-1,-2))
    angle = np.rad2deg(np.arccos(np.clip((tr-1.)/2.,-1.,1.)))
    dist = np.linalg.norm(t-goal[...,:3,3]/SCALE,axis=-1)
    return angle,dist


def valid_time(t,ids):
    if ids[0] < 0 or ids[-1] >= len(t):return False
    gaps = np.diff(t[ids[0]:ids[-1]+1])
    return bool(np.all((gaps>=.025)&(gaps<=.075)) and
                np.max(np.abs(t[ids]-t[ids[0]]-DT))<=.025)


def compare(T,goal):
    a,d = differences(T[:,:3,:3],T[:,:3,3],goal)
    return dict(angle_deg=a.tolist(),distance_m=d.tolist(),end_angle_deg=float(a[-1]),
                end_distance_m=float(d[-1]),max_angle_deg=float(a.max()),
                max_distance_m=float(d.max()),match=bool((a<=3.).all() and (d<=1.).all()))


def search(t,x,basis):
    # All frame starts are examined. Endpoint disagreement alone rejects a full match.
    valid_starts = [i for i in range(len(t)-120) if valid_time(t,i+INDEX)]
    start = np.asarray(valid_starts,np.int64)
    verify(len(start)>0,'no valid 6 s window')
    R=P.T@basis[start]@basis[start+120].transpose(0,2,1)@P
    t0=np.einsum('nij,nj->ni',P.T@basis[start],x[start+120]-x[start])
    out = dict(total=len(t)-120,valid=len(start),excluded=len(t)-120-len(start))
    for key,goal in TARGETS.items():
        a,d=differences(R,t0,goal[-1])
        both=start[(a<=3.)&(d<=1.)]
        passed=[int(i) for i in both if compare(relative(x,basis,i+INDEX),goal)['match']]
        out[key]=dict(best_angle_deg=float(a.min()),angle_start=int(start[a.argmin()]),
                      best_distance_m=float(d.min()),distance_start=int(start[d.argmin()]),
                      angles_ok=int((a<=3.).sum()),centres_ok=int((d<=1.).sum()),
                      endpoints_ok=len(both),matched=passed)
    return out


def video(folder,ids,n):
    wanted = set(ids)
    data=[]
    with av.open(str(folder/'video.hevc'),format='hevc') as stream:
        stream.streams.video[0].thread_count=2
        matrix=NATIVE@np.linalg.inv(K)
        count=0
        for i,frame in enumerate(stream.decode(video=0)):
            count+=1
            verify((frame.width,frame.height)==(1164,874),'native dimensions')
            if i not in wanted:continue
            image=frame.to_ndarray(format='rgb24')
            data.append(cv2.warpPerspective(image,matrix,(448,256),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP))
    verify(count==n and len(data)==len(ids),'video length does not match poses')
    return np.stack(data)


def export(args):
    raw,r,check=args
    key=r['key'];folder=raw/r['folder']; anchor=r['anchor']; ids=anchor+INDEX
    files={f:dict(sha256=sha(folder/f),bytes=(folder/f).stat().st_size) for f in FIELDS}
    verify(files['video.hevc']['sha256']==r['video_sha256'],key+' video hash')
    verify(files['global_pose/frame_times']['sha256']==r['sensors']['global_pose/frame_times'],key+' times')
    original=PREV/'inputs'/f'{key}.npz'
    verify(sha(original)==r['input_sha256'],key+' input hash')
    t,x,q=[np.asarray(np.load(folder/'global_pose'/s,allow_pickle=False),np.float64) for s in COORDS]
    t=t.ravel()
    verify(x.shape==(len(t),3) and q.shape==(len(t),4) and all(np.isfinite(v).all() for v in [t,x,q]),'pose dimensions')
    verify(valid_time(t,ids),key+' bad timestamps')
    basis=np.stack([camera_from_ecef(z) for z in q])
    T=relative(x,basis,ids)
    image=video(folder,ids,len(t))
    with np.load(original,allow_pickle=False) as obs:
        verify(np.array_equal(image[0],obs['rgb'][-1]) and np.array_equal(K,obs['K']),key+' independent cutoff')
        verify(obs['ids'][-1]==anchor and np.all(obs['ids']<=anchor) and
               np.array_equal(obs['times'],t[obs['ids']]), key+' cutoff times')
        speed=obs['speeds'][-1]
    # OpenCV right/down/forward -> front/left/up. Unit: metres.
    flu=T[:,[2,0,1],3]*[1.,-1.,-1.]
    disp=np.linalg.norm(flu,axis=1)
    yaw=np.degrees(np.arctan2(T[:,0,2],T[:,2,2]))
    te=(t[ids]-t[anchor]-DT)*1e3
    match={k:compare(T,g) for k,g in TARGETS.items()}
    scan=search(t,x,basis)
    # No past RGB or delivery input appears in a target file.
    where=OUT/ROLES[key]/(key+'.npz')
    labels=dict(target_rgb=image[1:],target_ids=ids[1:],time_s=t[ids[1:]],delta_s=t[ids[1:]]-t[anchor],
                timing_error_ms=te[1:],K=K,cutoff_id=np.array(anchor),cutoff_time_s=t[anchor],
                c2w_m=T[1:],center_flu_m=flu[1:],yaw_right_deg=yaw[1:],displacement_m=disp[1:],
                translated=disp[1:]>=1.)
    if not check and not where.exists():
        where.parent.mkdir(parents=True,exist_ok=True)
        temp=where.with_suffix('.staging.npz')
        np.savez_compressed(temp,**labels)
        temp.replace(where)
    with np.load(where,allow_pickle=False) as z:
        verify(set(labels)==set(z),key+' fields')
        for k,v in labels.items():
            verify(np.array_equal(z[k],v),key+' '+k)
    print(key,ROLES[key],round(float(disp[-1]),2),round(float(yaw[-1]),3),scan['valid'],flush=True)
    return dict(key=key,split=ROLES[key],day=r['day'],route=r['route'],folder=r['folder'],
                raw_files=files,source_frames=len(t),input_file=str(original.relative_to(ROOT)),input_sha256=sha(original),
                target_file=str(where.relative_to(OUT)),target_sha256=sha(where),target_bytes=where.stat().st_size,
                cutoff_id=anchor,cutoff_time_s=float(t[anchor]),last_frame=int(ids[-1]),last_time_s=float(t[ids[-1]]),
                speed_at_cutoff_mps=float(speed),max_dt_error_ms=float(np.abs(te).max()),end_displacement_m=float(disp[-1]),
                end_center_flu_m=flu[-1].tolist(),end_yaw_right_deg=float(yaw[-1]),translated_pairs=int(labels['translated'].sum()),
                translated_window=bool(disp[-1]>=1.),orbit=match,scan=scan)


def aggregate(rows):
    out=dict(windows=len(rows),pairs=len(rows)*60,translated_windows=sum(int(r['translated_window']) for r in rows),
             translated_pairs=sum(r['translated_pairs'] for r in rows),max_time_error_ms=max(r['max_dt_error_ms'] for r in rows),
             valid_starts=sum(r['scan']['valid'] for r in rows),excluded_starts=sum(r['scan']['excluded'] for r in rows))
    for k in TARGETS:
        cases=[r['scan'][k] for r in rows]
        out[k]=dict(angle_candidates=sum(r['angles_ok'] for r in cases),centre_candidates=sum(r['centres_ok'] for r in cases),
                    matches=sum(len(r['matched']) for r in cases),best_end_angle_deg=min(r['best_angle_deg'] for r in cases),
                    best_end_distance_m=min(r['best_distance_m'] for r in cases),fixed_matches=sum(r['orbit'][k]['match'] for r in rows))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    check=parser.parse_args().check
    for line in (OUT/'PLAN.sha256').read_text().splitlines():
        sig,p=line.split('  ')
        verify(sha(OUT/p)==sig,'frozen plan or prior changed')
    src=read(PRIOR);rows=src['rows']
    verify(set(x['key'] for x in rows)==set(ROLES) and len(rows)==12,'locked cohort')
    for k in ('day','route','video_sha256','history_sha256','input_sha256'):
        verify(len({x[k] for x in rows})==12,'duplicate '+k)
    with ThreadPoolExecutor(max_workers=3) as pool:
        built=list(pool.map(export,[(Path(src['raw_root']),r,check) for r in rows]))
    summary={s:aggregate([r for r in built if r['split']==s]) for s in GROUPS}
    summary['all']=aggregate(built)
    data=dict(source_manifest=str(PRIOR.relative_to(ROOT)),source_manifest_sha256=sha(PRIOR),raw_root=src['raw_root'],
              snapshot=src['snapshot'],plan_sha256=sha(OUT/'PLAN.md'),command='python3 -B -m V2.atlas_memory.motion',
              native_K=NATIVE.tolist(),K=K.tolist(),scale_hypothesis_units_per_m=SCALE,
              python=platform.python_version(),device=platform.machine()+' CPU',numpy=np.__version__,av=av.__version__,opencv=cv2.__version__,
              code={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'V2/atlas_factor/prepare.py',
                      ROOT/'V2/atlas_views/geometry.py',ROOT/'scripts/prepare_comma_pilot.py']},
              summary=summary,rows=built)
    dst=OUT/'manifest.json'
    if not check and not dst.exists():dst.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    verify(read(dst)==data,'manifest content mismatch')
    print(summary['all'],flush=True)

if __name__=='__main__':main()
