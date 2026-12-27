"""Recover observations for a history ending 0.5 s earlier. Read no prediction labels."""
from pathlib import Path
import argparse, json, time, hashlib
import numpy as np
from V2.atlas_views.inputs import ROOT, observations, sha

WIDE=ROOT/'runs/v2-camera-wide-20261213/wide'
RUN=ROOT/'runs/v4-stream-20261221/overlap'

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()

def prepare(check=False):
    from V2.atlas_factor.prepare import av,cv2
    cv2.setNumThreads(1)
    index=RUN/'index.json'
    if not check:RUN.mkdir(exist_ok=False)
    geom=json.loads((WIDE/'geometry.json').read_text())
    base=Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/geom['raw_snapshot']/'raw_data'
    items={}
    for row in json.loads((WIDE/'index.json').read_text()):
        if row['split']!='replay':continue
        key=row['key']
        cut=int(row['anchor'])
        ids=np.arange(cut-46,cut-9,10)[:,None]+np.arange(0,8,2)
        ids=ids.ravel()
        if ids[0]<0:
            items[key]=dict(used=False,reason='segment_start')
            continue
        path=base/row['folder']
        file,stamps=path/'video.hevc',path/'global_pose/frame_times'
        assert sha(file)==row['video_sha256'] and sha(stamps)==row['timestamps_sha256']
        ts=np.load(stamps).ravel()[ids]
        if np.any(np.abs(np.diff(ts)-np.diff(ids)*.05)>.035):
            items[key]=dict(used=False,reason='time_gap')
            continue
        rgb=[]
        wanted=set(ids.tolist())
        start=time.perf_counter()
        with av.open(str(file),format='hevc') as stream:
            stream.streams.video[0].thread_count=2
            for i,frame in enumerate(stream.decode(video=0)):
                if i in wanted:
                    x=cv2.warpPerspective(frame.to_ndarray(format='rgb24'),np.array(geom['matrix']),(832,256),
                               flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
                    rgb.append(x[:,192:-192].copy())
                if i>=ids[-1]:break
        elapsed=time.perf_counter()-start
        if len(rgb)!=16:
            items[key]=dict(used=False,reason='missing_frame')
            continue
        images=np.stack(rgb)
        obs=observations(row['source'])
        assert np.array_equal(ids[4:],obs['ids'][:12]) and np.array_equal(ts[4:],obs['times'][:12])
        if not np.array_equal(images[4:],obs['rgb'][:12]):
            items[key]=dict(used=False,reason='different_crop')
            continue
        saved=RUN/(key+'.npz')
        values=dict(ids=ids,times=ts,rgb=images,K=obs['K'])
        if not check:
            with saved.open('xb') as f:np.savez(f,**values)
        else:
            with np.load(saved) as data:assert all(np.array_equal(data[k],v) for k,v in values.items())
        items[key]=dict(used=True,route=row['route'],folder=row['folder'],video_sha=row['video_sha256'],
                        time_sha=row['timestamps_sha256'],last_id=int(ids[-1]),current_id=cut,
                        overlap_sha=digest(images[4:]),sha=sha(saved))
        print(key,cut-10,cut,round(elapsed,3),flush=True)
    record=dict(items=items,code=sha(Path(__file__)),geometry=sha(WIDE/'geometry.json'),av=av.__version__,opencv=cv2.__version__)
    if check:assert json.loads(index.read_text())==record
    else:
        with index.open('x') as f:json.dump(record,f,indent=2)
    print('previous group availability',sum(i['used'] for i in items.values()),len(items))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    prepare(p.parse_args().check)
