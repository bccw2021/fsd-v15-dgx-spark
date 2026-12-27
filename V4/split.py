"""Read-only source audit on CPU. No dependency on V4 predictions or trainable parameters.
Run from repository root: python3 -B -m V4.split [--check]
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from V3.data_audit import prior_windows, overlap, ROOT, OLD, HEAD, WIDE, ORIGINAL, JOINT, PAIRS
from V2.atlas_views import joint
from V2.atlas_factor.prepare import av, cv2

RUN = ROOT/'runs/v4-control-20261214'
MEM = ROOT/'runs/v3-memory-20261213'
BASE = ROOT/'runs/v3-reentry-20261214/anchor'
TRUTH = ROOT/'runs/v2-joint-20261213/truth'
SPEED = 'processed_log/CAN/speed'
STEER = 'processed_log/CAN/steering_angle'
CLOCK = 'global_pose/frame_times'
ORIENT = 'global_pose/frame_orientations'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def check_arrays(key, arrays, reference):
    for field, expected in reference.items():
        if not np.array_equal(arrays[field], expected):
            raise ValueError(f'{key}: {field} mismatch')


def packet(row, sparse, source, table, net, weight, raw, detector):
    key = row['key']
    train = row['split'] == 'train'
    a = row['anchor']
    folder = raw / row['folder']
    assert row['route'] == folder.parent.name and row['day'] == folder.parent.name.split('|')[1][:10]
    assert row['route'] == source['route'] and row['day'] == source['day']
    for name in (CLOCK, SPEED+'/t', SPEED+'/value', STEER+'/t', STEER+'/value'):
        assert source['hashes'][name] == sha(folder/name)
    assert row['timestamps_sha256'] == source['hashes'][CLOCK]
    clock = np.load(folder/CLOCK, allow_pickle=False).ravel()
    ids = a + np.add.outer([-30,-20,-10,0],[-6,-4,-2,0]).ravel()
    times = clock[ids]
    recent = ids[-4:]
    targets = a + np.arange(0,17,2)
    assert ids[0] >= 0 and ids[-1] == a and (np.diff(times) > 0).all()
    assert np.array_equal(recent,row['ids']) and np.array_equal(clock[recent],row['times'])
    dt = clock[targets]-clock[a]
    max_ms = float(np.max(np.abs(dt - np.arange(9)*.1))*1000)
    assert (np.diff(dt)>0).all() and max_ms < 25
    assert sparse['anchor'] == a and sparse['cutoff_s'] == clock[a]
    path = MEM/'history'/(key+'.npz')
    assert sha(path) == sparse['sha256']
    with np.load(path,allow_pickle=False) as file:
        extra, past, cutoff = file['ids'], file['rgb'], file['vertical']
        velocity, stamp = file['speed'], file['speed_time_s']
        assert np.array_equal(clock[extra],file['times']) and file['cutoff_s']==clock[a]
        assert np.array_equal(extra, sparse['ids']) and (extra<recent[0]).all()
    assert digest(cutoff)==sparse['vertical_sha256'] and digest(past)==sparse['rgb_sha256']
    assert row['video_sha256'] == sparse['source_sha256']['video.hevc']

    # Direct search of the full list instead of the acquisition code's binary search.
    can, ages = {}, {}
    for signal,name in [(SPEED,'speed'), (STEER,'steer')]:
        t,u = [np.load(folder/signal/f,allow_pickle=False).ravel() for f in ('t','value')]
        assert np.all(np.diff(t)>=0) and len(t)==len(u)
        pick = [np.flatnonzero(t<=ts)[-1] for ts in times]
        age = times - t[pick]
        assert np.isfinite(u[pick]).all() and (age>=0).all() and (age<=.1).all()
        can[name] = (u[pick], t[pick])
        ages[name] = float(age.max())*1000
        if signal==SPEED:
            accepted = []
            for index in range(a-60,a,10):
                if index<0:continue
                matches=np.flatnonzero(t<=clock[index])
                if matches.size and clock[index]-t[matches[-1]]<=.1:
                    accepted.append((index, t[matches[-1]], u[matches[-1]]))
            assert np.array_equal(np.array(accepted).reshape(-1,3),np.column_stack((extra,stamp,velocity)))
            ages['sparse'] = float(np.max(clock[extra]-stamp,initial=0))*1000

    path = (MEM/'data' if train else WIDE)/(key+'.npz')
    assert sha(path)==row['sha256']==sparse['packet_sha256']
    with np.load(path,allow_pickle=False) as z:
        wide = z['wide' if train else 'rgb']
        assert digest(wide)==row['rgb_sha256'] and digest(wide[:,:,192:640])==row['center_sha256']
        assert np.array_equal(wide[-1],cutoff[176:432])
        check_arrays(key,z,dict(ids=recent,times=clock[recent],K=read(WIDE/'geometry.json')['K']))
        if train:
            check_arrays(key,z,dict(history=wide[:,:,192:640],target_ids=targets,target_times=clock[targets]))
            target = z['target']
            assert digest(target)==row['target_sha256']
    evidence = read(MEM/'vehicles'/('cutoff-'+key+'.json'))
    assert evidence['cutoff_only'] and evidence['digest']==digest(wide[-1])
    assert evidence['time_s']==clock[a] and evidence['frame']==a
    assert evidence['packet']==str(path.relative_to(ROOT))
    assert evidence['model']==detector.info
    observed = detector(wide[-1])
    assert [[*b['xyxy'],b['score']] for b in observed]==evidence['boxes']
    assert [b['label'] for b in observed]==evidence['labels']
    course = row['route'].split('|')[0]
    mount = joint.mount_id(course,row['day'])
    v,s = [torch.tensor(can[f][0][None],dtype=torch.float32) for f in ('speed','steer')]
    device = torch.tensor([joint.DEVICES.index(course)],dtype=torch.float32)
    labels = None
    trajectory_diff=0.0
    if train:
        assert source['previous']==source['role']=='train'
        rec = table[key]
        assert rec['checkpoint_sha256']==weight and rec['mount']==mount and rec['base'] is None
        assert rec['wide_sha256']==row['sha256'] and rec['video_sha256']==row['video_sha256']
        check_arrays(key,rec,dict(ids=ids,times_s=times,speed_mps=can['speed'][0],speed_time_s=can['speed'][1],
                                 steer_deg=can['steer'][0],steer_time_s=can['steer'][1]))
        assert set(rec['inputs_sha256'])=={CLOCK,SPEED+'/t',SPEED+'/value',STEER+'/t',STEER+'/value'}
        for name,h in rec['inputs_sha256'].items():assert source['hashes'][name]==h
        for name,h in rec['sources_sha256'].items():assert sha(ROOT/name)==h
        xy,yaw,_ = net(v,s,device,torch.tensor([mount]),base=None)
        xy, yaw = xy[0,:8].numpy(), yaw[0,:8].numpy()
        check_arrays(key,rec,dict(xy_m=xy,yaw_right_deg=yaw))
        poses = np.array(rec['poses_m'])
        rgb = wide[:,:,192:640].copy()
        assert row['orientation_sha256']==sha(folder/ORIENT)
        rot = np.load(folder/ORIENT,allow_pickle=False)[targets]
        w,x,y,z = (rot/np.linalg.norm(rot,axis=1,keepdims=True)).T
        front = np.stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)],1)
        right = np.stack([2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)],1)
        actual = np.degrees(np.arctan2(front[1:]@right[0],front[1:]@front[0]))
        np.testing.assert_allclose(actual,row['real_yaw_right_deg'],atol=1e-7,rtol=0)
        labels = vehicle_labels(key,targets,target,detector)
    else:
        target = np.load(TRUTH/(key+'.npy'),allow_pickle=False)
        drv = read(BASE/key/'driver.json')
        path = (HEAD/'dataset' if key.startswith('curve-') else ORIGINAL)/(key+'.npz')
        assert sha(path)==drv['source_sha256']
        with np.load(path,allow_pickle=False) as zf:
            check_arrays(key,zf,dict(history_ids=ids,history_time_s=times,
                       history_speed_mps=can['speed'][0],history_speed_time_s=can['speed'][1]))
            rgb=zf['history']
        check_arrays(key,drv['heading'],dict(steering_timestamp_s=can['steer'][1],steering_angle_deg=can['steer'][0]))
        assert drv['checkpoint_sha256']==read(OLD/'checkpoint-inspection.json')['checkpoint_sha256']
        assert weight==drv['joint']['checkpoint_sha256'] and drv['joint']['mount_id']==mount
        base=torch.tensor(drv['joint']['base_trajectories'],dtype=torch.float32)
        idx = drv['joint']['base_selected']
        assert idx==drv['selected']==int(np.argmax(drv['scores']))
        xy,yaw,_ = net(v.expand(3,-1),s.expand(3,-1),device.expand(3),torch.full((3,),mount),base)
        trajectory_diff=float(np.max(np.abs(xy[:,joint.KNOTS,:].numpy()-np.array(drv['trajectories']))))
        assert trajectory_diff < .0001
        xy, yaw = xy[idx,:8].numpy(), yaw[idx,:8].numpy()
        poses = np.asarray(read(BASE/key/'result.json')['trace']['target_c2w_m'])
        np.testing.assert_allclose(yaw,drv['heading']['yaw_right_deg'],atol=.0001,rtol=0)
    # Camera coordinates are right, down, forward. The model outputs forward, left.
    assert poses.shape==(9,4,4) and np.array_equal(poses[0],np.eye(4))
    pos_diff=float(np.max(np.abs(poses[1:,:3,3]-np.column_stack([-xy[:,1],np.zeros(8),xy[:,0]]))))
    angle_diff=float(np.max(np.abs(np.degrees(np.arctan2(poses[1:,0,2],poses[1:,2,2]))-yaw)))
    assert max(pos_diff,angle_diff)<.0001
    assert np.array_equal(rgb[-4:],wide[:,:,192:640]) and np.array_equal(target[0],rgb[-1])
    assert target.shape==(9,256,448,3)
    return dict(key=key,split=row['split'],day=row['day'],route=row['route'],folder=row['folder'],anchor=a,
        video_sha256=row['video_sha256'],history_sha256=sparse['sha256'],packet_sha256=row['sha256'],
        skipped=sparse['skipped_by_offset'],can_max_age_ms=ages,max_target_time_error_ms=max_ms,
        max_xy_diff_m=pos_diff,max_angle_diff_deg=angle_diff,max_trajectory_diff_m=trajectory_diff,
        request_sha256=digest(poses),request_xy_m=xy.tolist(),request_yaw_right_deg=yaw.tolist(),
        vehicle_train=labels,cutoff_boxes=len(observed),cutoff_vertical=digest(cutoff),
        sparse={str(i):digest(f) for i,f in zip(extra,past,strict=True)},
        wide={str(i):digest(f) for i,f in zip(recent,wide,strict=True)},
        center={str(i):digest(f) for i,f in zip(ids[-len(rgb):],rgb,strict=True)},
        future={str(i):digest(f) for i,f in zip(targets[1:],target[1:],strict=True)})


def vehicle_labels(key,ids,target,detector):
    v = MEM/'vehicles'
    meta = read(v/(key+'.json'))
    labels = read(v/'train.json')['train'][key]
    assert labels==meta['stats'] and meta['purpose']=='training loss only'
    assert labels['target_sha256']==digest(target) and meta['ids']==ids[1:].tolist()
    assert meta['model']==detector.info
    boxes = [detector(img) for img in target[1:]]
    assert boxes==meta['detections']
    mask = np.zeros((8,256,448),bool)
    for j,frame in enumerate(boxes):
        for box in frame:
            x,y,r,b = box['xyxy']
            mask[j,int(y):int(np.ceil(b)),int(x):int(np.ceil(r))] = True
    path=v/(key+'.npz')
    assert sha(path)==labels['sha256']
    with np.load(path,allow_pickle=False) as f:assert np.array_equal(f['mask'],mask)
    assert digest(mask)==labels['mask_sha256'] and mask.sum()==labels['pixels']
    return labels


def from_raw(group):
    folder, rows, geom = group
    checks=defaultdict(list)
    for row in rows:
        for k in ('sparse','wide','center','future'):
            for j,pixel_hash in row[k].items():checks[int(j)].append((k,pixel_hash))
        checks[row['anchor']].append(('vertical',row['cutoff_vertical']))
    assert {r['video_sha256'] for r in rows}=={sha(folder/'video.hevc')}
    # Reconstruct the sampling matrix from physical intrinsics, then re-decode HEVC.
    matrix = np.array(geom['original_K']) @ np.linalg.inv(np.array(geom['K']))
    np.testing.assert_allclose(matrix,geom['matrix'],atol=1.e-10,rtol=0)
    count = len(checks)
    with av.open(str(folder/'video.hevc'),format='hevc') as stream:
        stream.streams.video[0].thread_count=2
        for i,frame in enumerate(stream.decode(video=0)):
            if i not in checks:continue
            assert (frame.width,frame.height)==(1164,874)
            full=cv2.warpPerspective(frame.to_ndarray(format='rgb24'),matrix,(832,608),
                flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
            for name,x in checks.pop(i):
                rgb=full if name=='vertical' else full[176:432]
                if name in ('center','future'):rgb=rgb[:,192:640]
                assert x==digest(rgb),(name,folder,i)
            if not checks:break
    assert not checks,(folder,checks.keys())
    return count


def metadata():
    from V3.memory.vehicle_detector import Detector
    torch.set_num_threads(1)
    detector = Detector()
    net, weight, _ = joint._load()
    assert not net.training and all(not p.requires_grad for p in net.parameters())
    table = read(MEM/'data/requests.json')
    old = read(WIDE/'index.json')
    train = read(MEM/'data/index.json')
    test = [r for r in old if r['split']=='replay']
    assert len(train)==len(table)==32 and len(test)==47
    segments = {s['folder']:s for s in read(HEAD/'segments.json')}
    snapshot = read(WIDE/'geometry.json')['raw_snapshot']
    raw = Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/snapshot/'raw_data'
    results = {}
    for split,rows in [('train',train),('replay',test)]:
        h=read(MEM/'history'/(split+'.json'))
        assert h['geometry']['snapshot']==snapshot
        history={r['key']:r for r in h['rows']}
        results[split]=[]
        for r in rows:
            key=r['key']
            row=packet(r,history[key],segments[r['folder']],table,net,weight,raw,detector)
            results[split].append(row)
        print('CAN, joint trajectory and detector verified',split,len(rows),flush=True)
    return results,train,test,old,h,raw,weight,detector.info


def raw_checks(results,h,raw):
    folders = defaultdict(list)
    for rows in results.values():
        for row in rows:folders[row['folder']].append(row)
    tasks=[(raw/folder,rows,h['geometry']) for folder,rows in folders.items()]
    counts=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for c in pool.map(from_raw,tasks):
            counts.append(c)
            if len(counts)%10==0:print('HEVC checks',len(counts),'/',len(tasks),flush=True)
    return dict(segments=len(counts),distinct_segment_frames=sum(counts))


def describe(rows):
    def count(k):return len({r[k] for r in rows})
    return dict(windows=len(rows), routes=count('route'), dates=count('day'), videos=count('video_sha256'),
                folders=count('folder'), by_date=dict(sorted(Counter(r['day'] for r in rows).items())))


def summarize(rows):
    result = describe(rows)
    result.update({key:max(r[key] for r in rows) for key in
                   ('max_target_time_error_ms','max_xy_diff_m','max_angle_diff_deg','max_trajectory_diff_m')})
    result.update(sparse_frames=sum(len(r['sparse']) for r in rows),
                  center_frames=sum(len(r['center']) for r in rows),
                  full_sparse_windows=sum(len(r['sparse'])==6 for r in rows),
                  skip_reasons=dict(Counter(cause for r in rows for cause in r['skipped'].values())),
                  cutoff_boxes=sum(r['cutoff_boxes'] for r in rows),
                  max_sensor_age_ms={k:max(r['can_max_age_ms'][k] for r in rows) for k in ('speed','steer','sparse')},
                  future_frames=len(rows)*8)
    return result


def splits(train,test,old,raw,results):
    groups = dict(memory=train,original=[r for r in test if not r['key'].startswith('curve-')],
                  curves=[r for r in test if r['key'].startswith('curve-')],
                  heldout=[r for r in old if r['split']=='heldout'])
    idx,counts=prior_windows()
    tables={k:{n:overlap(rows,by_folder) for n,by_folder in idx.items()} for k,rows in groups.items()}
    raw_paths=sorted(p.parent.relative_to(raw).as_posix() for p in raw.glob('Chunk_*/*/*/video.hevc'))
    routes = {f.split('/')[1] for f in raw_paths}
    fit,selection = [{f.split('/')[1] for f in idx[n]} for n in ('road_train','road_selection')]
    assert len(raw_paths)==2035 and len(routes)==178 and not (fit&selection) and routes==fit|selection
    result=dict(summary={k:describe(rows) for k,rows in groups.items()}, windows=counts,previous=tables,
        raw_segments=len(raw_paths), raw_inventory_sha256=hashlib.sha256('\n'.join(raw_paths).encode()).hexdigest(),
        raw_routes=len(routes),road_train_routes=len(fit),road_selection_routes=len(selection),
        available_routes=sorted(routes-fit-selection),common_with_memory={})
    for name in ('train','dev','heldout','replay'):
        rows=[r for r in old if r['split']==name]
        common={k:len(set(r[k] for r in rows)&set(r[k] for r in train)) for k in
                   ('day','route','video_sha256','center_sha256','rgb_sha256')}
        if name!='train':assert not any(common.values()),name
        result['common_with_memory'][name]=common
    hashes=[]
    for split in ('train','replay'):
        hashes.append({h for r in results[split] for k in ('center','sparse','wide','future')
                       for h in r[k].values()})
    result['common_rgb_sha256']=sorted(hashes[0]&hashes[1])
    assert not result['common_rgb_sha256']
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    a=parser.parse_args()
    if not __debug__:raise RuntimeError('Python assertions required')
    results,train,test,old,h,raw,weight,detector=metadata()
    apart=splits(train,test,old,raw,results)
    labels=[r['vehicle_train'] for r in results['train']]
    totals={k:sum(r[k] for r in labels) for k in ('boxes','frames','pixels')}
    totals['windows']=sum(r['boxes']>0 for r in labels)
    assert totals==read(MEM/'vehicles/train.json')['total']
    raw_result=raw_checks(results,h,raw)
    paths=[Path(__file__).resolve(),ROOT/'V4/PLAN.md',ROOT/'V3/data_audit.py',ROOT/'V3/memory/data.py',
           ROOT/'V3/memory/vehicle_detector.py',ROOT/'V3/memory/history.py',ROOT/'V2/atlas_views/joint.py',
           MEM/'vehicles/train.json',MEM/'history/train.json',MEM/'history/replay.json',MEM/'data/requests.json',
           MEM/'data/index.json',WIDE/'index.json',WIDE/'geometry.json',HEAD/'segments.json',HEAD/'observed_can.json',
           OLD/'data-manifest.json',OLD/'validation-selection.json',OLD/'checkpoint-inspection.json',PAIRS,
           JOINT/'fit_dev.npz',JOINT/'config.json',JOINT/'best.pt',BASE/'metrics.json']
    data=dict(snapshot=h['geometry']['snapshot'],source=str(raw),joint_sha256=weight,
        environment=dict(torch=str(torch.__version__),numpy=np.__version__,cv2=cv2.__version__,av=av.__version__,device='CPU'),
        hashes={str(p.relative_to(ROOT)):sha(p) for p in paths},detector=detector,vehicle_labels=totals,
        train_turns=dict(left=sum(r['angle_deg']<0 for r in train),right=sum(r['angle_deg']>0 for r in train),
                         absolute_yaw_at_least_13_61_deg=sum(abs(r['angle_deg'])>=13.61 for r in train)),
        summary={k:summarize(rows) for k,rows in results.items()},splits=apart,decoded=raw_result,records=results)
    out=RUN/'split.json'
    text=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if a.check or out.exists():
        assert out.read_text()==text
    else:
        with out.open('x') as f:f.write(text)
    print('checked',out,sha(out),raw_result,flush=True)


if __name__=='__main__':main()
