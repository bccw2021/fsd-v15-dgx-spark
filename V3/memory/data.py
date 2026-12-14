"""Mine disjoint real 20 Hz turns. The sampling label is kept out of the model request."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import collections
import numpy as np
import torch
from V3.common import ROOT, save, read, sha, digest
from V3.turn.requests import HEAD, BASE, HISTORY, observed, camera, verified
from V2.atlas_views import joint
OUT = ROOT/'runs/v3-memory-20261213/data'
G = read(BASE/'geometry.json')
RAW = Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/G['raw_snapshot']/'raw_data'
CLOCK='global_pose/frame_times'
ROT='global_pose/frame_orientations'
LAG=60
FUT=np.arange(2,17,2)
BIG=13.61

def yaw(q, anchors):
    """Fused camera right-positive yaw. wxyz is the camera-to-world rotation."""
    w,x,y,z=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
    f=np.stack([1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)],axis=1)
    r=np.stack([2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)],axis=1)
    forward=f[anchors+16]
    local=np.column_stack([(basis[anchors]*forward).sum(axis=-1) for basis in (f,r)])
    return np.rad2deg(np.arctan2(local[:,1],local[:,0]))

def scan(arg):
    i,seg,prev=arg
    path=RAW/seg['folder']
    times=np.load(path/CLOCK).ravel()
    q=np.load(path/ROT)
    anchors=np.arange(LAG,len(times)-16)
    dt=np.diff(times)
    bad=(abs(dt-.05)>.025)|(abs(np.linalg.norm(q[1:],axis=1)-1)>.01)
    check=np.r_[0,np.cumsum(bad)]
    ok=check[anchors+16]==check[anchors-LAG]
    for x in prev:
        ok &= abs(x-anchors)>LAG+16
    y=yaw(q,anchors)
    ok &= abs(y)>=8.
    if not ok.any():return []
    out=[]
    for x,a in zip(anchors[ok],y[ok]):
        if np.max(abs(times[x-LAG:x+17]-times[x]-np.arange(-LAG,17)*.05))>=.009: continue
        out.append((i,int(x),float(a)))
    return out

def gather():
    segments=read(HEAD/'segments.json')
    old=read(BASE/'index.json')
    train=[r for r in old if r['split']=='train']
    ignore={r['day'] for r in old if r['split']!='train'}
    args=[(i,s,[r['anchor'] for r in train if s['folder']==r['folder']]) for i,s in enumerate(segments) if s['role']=='train' and s['previous']=='train' and s['day'] not in ignore]
    with ThreadPoolExecutor(5) as pool:
        raw=[item for items in pool.map(scan,args) for item in items]
    return raw,segments,old,len(args)

def prioritize(raw):
    result=[]
    for i,x,a in sorted(raw,key=lambda p: -abs(p[2])):
        if all(j!=i or abs(y-x)>LAG+16 for j,y,_ in result):
            result.append((i,x,a))
    return result

def build_row(arg):
    from scripts.miniworld_online_ground_truth import _camera_from_ecef
    key,i,seg,x,a=arg
    f=RAW/seg['folder']
    for k in (CLOCK,ROT):
        verified(f/k,seg['hashes'][k])
    clocks=np.load(f/CLOCK)
    q=np.load(f/ROT)
    clock=clocks.ravel()
    ids=(x+HISTORY[-4:])
    R=_camera_from_ecef(q[x])
    d=np.array([R@_camera_from_ecef(q[j]).T[:,0] for j in x+FUT])
    angles=np.rad2deg(np.arctan2(d[:,1],d[:,0]))
    np.testing.assert_allclose(angles[-1],a,rtol=0,atol=1e-7)
    assert seg['previous']=='train' and seg['role']=='train'
    for field in ('speed','steering_angle'):
        observed(f,field,clock[x+HISTORY],seg['hashes'],{})
    return dict(key=key,split='train',source='raw',folder=seg['folder'],route=seg['route'],
                day=seg['day'],anchor=x,ids=ids.tolist(),times=clock[ids].tolist(),
                target_ids=(x+np.arange(0,17,2)).tolist(),target_times=clock[x+np.arange(0,17,2)].tolist(),
                real_yaw_right_deg=angles.tolist(),angle_deg=a,large=bool(abs(a)>=BIG),
                segment_index=i,timestamps_sha256=seg['hashes'][CLOCK],orientation_sha256=seg['hashes'][ROT],
                video_sha256=sha(f/'video.hevc'))

def publish(name,obj,check=False):
    path=OUT/name
    if check or path.exists():assert read(path)==obj,name
    else:save(path,obj)

def select(check=False):
    raw,segs,old,n=gather()
    seq=prioritize(raw)
    turns=[r for r in seq if abs(r[2])>=BIG]+[r for r in seq if 0<r[2]<BIG]
    turns=sorted(turns[:32],key=lambda a:-a[2])
    assert len(turns)==32
    counter=collections.Counter()
    args=[]
    for i,x,a in turns:
        name='right' if a>0 else 'left'
        key=f'{name}-{counter[name]:02d}'
        counter[name]+=1
        args.append((key,i,segs[i],x,a))
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(build_row,args))
    for k in ('video_sha256','day','route'):
        assert not {r[k] for r in rows}&{r[k] for r in old if r['split']!='train'}
    for j,r in enumerate(rows):
        for r2 in old+rows[:j]:
            if r2['video_sha256']==r['video_sha256']:
                assert abs(r2['anchor']-r['anchor'])>LAG+16
    print(counter,n,len(raw),len(seq),len(set(r['day'] for r in rows)),len(set(r['route'] for r in rows)))
    publish('selection.json',rows,check)
    return rows

def decode(arg):
    from V2.atlas_factor.prepare import av,cv2
    r,check=arg
    ids=np.array(r['ids'])
    dst=np.array(r['target_ids'])
    wanted=set(ids)|set(dst)
    photos={}
    with av.open(str(RAW/r['folder']/'video.hevc'),format='hevc') as stream:
        stream.streams.video[0].thread_count=2
        for j,frm in enumerate(stream.decode(video=0)):
            if j in wanted:
                assert (frm.width,frm.height)==(1164,874)
                photos[j]=cv2.warpPerspective(frm.to_ndarray(format='rgb24'),np.array(G['matrix']),(832,256),
                        flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
            if j==dst[-1]:break
    assert wanted==set(photos),(r['key'],wanted-set(photos),j)
    wide=np.stack([photos[k] for k in ids])
    history=wide[:,:,192:640].copy()
    target=np.stack([photos[k][:,192:640] for k in dst])
    assert np.array_equal(history[-1],target[0])
    arrays=dict(wide=wide,history=history,target=target,ids=ids,times=np.array(r['times']),K=np.array(G['K']),
                target_ids=dst,target_times=np.array(r['target_times']))
    path=OUT/(r['key']+'.npz')
    if path.exists() or check:
        with np.load(path,allow_pickle=False) as z:
            assert set(z.files)==set(arrays)
            assert all(np.array_equal(a,z[k]) for k,a in arrays.items())
    else:
        tmp=path.with_suffix('.part')
        with tmp.open('wb') as fp:
            np.savez(fp,**arrays)
        tmp.replace(path)
    print('decoded',r['key'],j,flush=True)
    return dict(r,sha256=sha(path),center_sha256=digest(history),rgb_sha256=digest(wide),
                target_sha256=digest(target),left_sha256=digest(wide[:,:,:192]),right_sha256=digest(wide[:,:,640:]))

def materialize(rows,check=False):
    from V2.atlas_factor.prepare import K,NATIVE,av,cv2
    assert np.array_equal(K,G['K']) and np.array_equal(NATIVE,G['native'])
    assert G['av']==av.__version__ and G['cv2']==cv2.__version__
    with ThreadPoolExecutor(4) as pool:
        found=list(pool.map(decode,[(r,check) for r in sorted(rows,key=lambda r:-r['anchor'])]))
    index=sorted(found,key=lambda r:(r['key'].startswith('left'),r['key']))
    assert [r['key'] for r in index]==[r['key'] for r in rows]
    publish('index.json',index,check)
    return index

@torch.inference_mode()
def requests(index,check=False):
    """The only numeric inputs to this model are observed CAN, device and mounting group."""
    torch.set_num_threads(1)
    model,weights,_=joint._load()
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert tuple(joint.OFFSETS[:8])==tuple(FUT)
    segments=read(HEAD/'segments.json')
    sources={str(p.relative_to(ROOT)):sha(p) for p in (HEAD/'segments.json', ROOT/'V2/atlas_views/heading.py',
                ROOT/'V2/atlas_views/joint.py',ROOT/'V3/turn/requests.py',BASE/'index.json')}
    config=read(joint.JOINT_RUN/'config.json')['provenance']
    assert all(sources[k]==config[k] for k in list(sources)[:3])
    out={}
    for row in index:
        key=row['key']
        f=RAW/row['folder']
        seg=segments[row['segment_index']]
        assert seg['folder']==row['folder'] and seg['role']==row['split']=='train'
        hashes=seg['hashes']
        files={CLOCK:verified(f/CLOCK,hashes[CLOCK])}
        ids=row['anchor']+HISTORY
        times=np.load(f/CLOCK).ravel()[ids]
        assert np.array_equal(ids[-4:],row['ids']) and np.array_equal(times[-4:],row['times'])
        v,vt=observed(f,'speed',times,hashes,files)
        s,st=observed(f,'steering_angle',times,hashes,files)
        assert v.min()>=0 and v.max()<=70 and np.abs(s).max()<900
        dev=row['route'].split('|')[0]
        mount=joint.mount_id(dev,row['day'])
        xy,yaw_,_=model(torch.tensor(v[None],dtype=torch.float32),torch.tensor(s[None],dtype=torch.float32),
                         torch.tensor([joint.DEVICES.index(dev)],dtype=torch.float32),
                         torch.tensor([mount],dtype=torch.long),base=None)
        poses=camera(xy[0,:8].numpy(),yaw_[0,:8].numpy())
        out[key]=dict(key=key,split='train',route=row['route'],folder=row['folder'],day=row['day'],
                      anchor=row['anchor'],wide_sha256=row['sha256'],video_sha256=row['video_sha256'],
                      ids=ids.tolist(),times_s=times.tolist(),speed_mps=v.tolist(),speed_time_s=vt.tolist(),
                      steer_deg=s.tolist(),steer_time_s=st.tolist(),device=dev,mount=mount,snapshot=G['raw_snapshot'],
                      inputs_sha256=files,sources_sha256=sources,checkpoint_sha256=weights,base=None,
                      joint_contract=joint.CONTRACT,yaw_right_deg=yaw_[0,:8].tolist(),
                      xy_m=xy[0,:8].tolist(),poses_m=poses.tolist())
    publish('requests.json',out,check)
    return out

def relative_yaw(q0,q1):
    # Inverse(q0) quaternion multiplication q1, independent of the matrix path.
    a=q0/np.linalg.norm(q0)
    b=q1/np.linalg.norm(q1,axis=-1,keepdims=True)
    w=b[:,0]*a[0]+b[:,1:]@a[1:]
    x,y,z=(a[0]*b[:,1:]-a[1:]*b[:,0:1]-np.cross(a[1:],b[:,1:])).T
    return np.rad2deg(np.arctan2(2*(x*y+w*z),1-2*(y*y+z*z)))

def verify(index,req,check=False):
    prior=read(BASE/'index.json')
    assert len(index)==len(req)==len({w['key'] for w in index})==32
    assert set(req)=={w['key'] for w in index}
    assert len([w for w in prior if w['split']=='train'])==64
    yaw_diff=[]
    ages=[]
    delays=[]
    angles=[]
    requested=[]
    for r in index:
        key=r['key']
        p=OUT/(key+'.npz')
        assert sha(p)==r['sha256']==req[key]['wide_sha256']
        t=np.load(RAW/r['folder']/CLOCK).ravel()
        a=r['anchor']
        assert r['ids']==list(range(a-6,a+1,2))
        assert r['target_ids']==list(range(a,a+17,2))
        assert np.array_equal(t[r['ids']],r['times'])
        assert np.array_equal(t[r['target_ids']],r['target_times'])
        with np.load(p,allow_pickle=False) as z:
            assert z['wide'].shape==(4,256,832,3) and z['target'].shape==(9,256,448,3)
            assert np.array_equal(z['wide'][:,:,192:640],z['history'])
            assert np.array_equal(z['history'][-1],z['target'][0])
            for k in ('ids','times','target_ids','target_times'):
                assert np.array_equal(z[k],r[k])
            assert all(digest(z[k])==r[name+'_sha256'] for k,name in
                       (('history','center'),('wide','rgb'),('target','target')))
        ages.extend((np.array(req[key]['times_s'])-req[key][f+'_time_s']) for f in ('speed','steer'))
        delays.append(t[a+FUT]-t[a]-.05*FUT)
        q=np.load(RAW/r['folder']/ROT)
        label=relative_yaw(q[a],q[a+FUT])
        yaw_diff.append(label-r['real_yaw_right_deg'])
        angles.append(label)
        requested.append(req[key]['yaw_right_deg'])
    assert np.min(ages)>=0 and np.max(ages)<=.1
    assert np.max(np.abs(delays))<.009 and np.max(np.abs(yaw_diff))<1e-7
    angles=np.array(angles)
    requested=np.array(requested)
    assert (np.sign(angles[:,-1])==np.sign(requested[:,-1])).all()
    groups={}
    for name,keep in [('right',angles[:,-1]>0),('left',angles[:,-1]<0)]:
        act=angles[keep,-1]
        pred=requested[keep,-1]
        groups[name]=dict(n=len(act),abs_yaw_ge_13_61=int(sum(abs(act)>=BIG)),
                          observed_deg_min=float(min(act)),observed_deg_max=float(max(act)),
                          request_deg_min=float(min(pred)),request_deg_max=float(max(pred)),
                          request_label_abs_deg_last=float(abs(pred-act).mean()),
                          request_label_abs_deg_all=float(abs(requested[keep]-angles[keep]).mean()))
    overlaps={}
    for split in ('train','dev','replay','heldout'):
        before=[r for r in prior if r['split']==split]
        overlaps[split]={key:len({r[key] for r in before}&{r[key] for r in index})
                         for key in ['day','route','video_sha256','center_sha256']}
        if split!='train':assert not any(overlaps[split].values())
    min_gap=min(abs(r['anchor']-w['anchor']) for j,r in enumerate(index)
                for w in prior+index[:j] if w['video_sha256']==r['video_sha256'])
    assert min_gap>LAG+16
    result=dict(snapshot=G['raw_snapshot'],groups=groups,windows=len(index),future_frames=len(index)*8,
        videos=len({w['video_sha256'] for w in index}),routes=len({w['route'] for w in index}),
        dates=len({w['day'] for w in index}),coverage=dict(history_s=3,period_s=.05,
            min_gap_if_same_video_frames=min_gap,max_can_age_ms=float(1000*np.max(ages)),
            max_target_timestamp_error_ms=float(1000*np.max(np.abs(delays))),
            quaternion_check_max_error_deg=float(np.max(np.abs(yaw_diff)))),
        prior_intersections=overlaps,
        method='Scan 20 Hz anchors from original train segments. Exclude previous windows plus/minus 76 frames. '
               'Greedy strongest absolute yaw within overlapping intervals. Keep all peaks >=13.61 degrees, '
               'then the next two strongest right turns. No mirrored clips counted.',
        caveats='Training-only turn mining uses recorded future yaw. Model requests use historical CAN and a '
                'frozen joint head with no visual distance fusion. Fused poses are estimates. The new windows '
                'share some dates and routes with old training material. They do not establish generalization.',
        hashes={str(p.relative_to(ROOT)):sha(p) for p in (OUT/'index.json',OUT/'requests.json',
            OUT/'selection.json',HEAD/'segments.json',BASE/'index.json',BASE/'geometry.json',Path(__file__))})
    publish('audit.json',result,check)
    print('verified',result['windows'],result['groups'],result['coverage'])

def main():
    if not __debug__:raise RuntimeError('Checks require assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true',help='Compare frozen records, CAN and source fingerprints')
    parser.add_argument('--decode',action='store_true',help='Also re-decode every packet on --check')
    args=parser.parse_args()
    selection=select(args.check)
    if args.check and not args.decode:
        index=read(OUT/'index.json')
        assert len(selection)==len(index)
        assert all(all(r[k]==v for k,v in src.items()) for src,r in zip(selection,index))
    else:
        index=materialize(selection,args.check)
    req=requests(index,args.check)
    verify(index,req,args.check)

if __name__=='__main__':
    main()
