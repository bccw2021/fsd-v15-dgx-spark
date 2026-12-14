"""Host-only verification of sparse history and sample reprojection from the raw HEVC."""
import argparse
from pathlib import Path

import numpy as np

from V2.atlas_factor.prepare import decode
from .history import OUT, WIDE, RUN, CLOCK, CAN_TIME, CAN_VALUE, read, sha, digest


def pixel_check(frame, image, camera, native):
    # Direct pinhole coordinates, then the 1/32 pixel sampling grid used by OpenCV.
    # Recompute a deterministic grid including all four image corners in NumPy.
    y,x = np.meshgrid(np.r_[0:256:5,255], np.r_[0:832:7,831], indexing='ij')
    u = np.round(32*((x-camera[0,2])*native[0,0]/camera[0,0]+native[0,2]))/32
    v = np.round(32*((y-camera[1,2])*native[1,1]/camera[1,1]+native[1,2]))/32
    u,v = np.clip(u,0,frame.shape[1]-1),np.clip(v,0,frame.shape[0]-1)
    a,b = u.astype(int),v.astype(int)
    c,d = np.minimum(a+1,frame.shape[1]-1),np.minimum(b+1,frame.shape[0]-1)
    du,dv = (u-a)[...,None],(v-b)[...,None]
    rgb = (1-dv)*((1-du)*frame[b,a]+du*frame[b,c])+dv*((1-du)*frame[d,a]+du*frame[d,c])
    err = np.abs(rgb-image[y,x])
    assert np.max(err) <= .50001
    return int(y.size),float(err.max())


def verify():
    geo = read(WIDE/'geometry.json')
    raw = Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/geo['raw_snapshot']/'raw_data'
    results = dict(windows=0, exposures=0, checked_raw=[], max_can_age_ms=0., sample_pixels=0,
                   history_sha256=sha(Path(__file__).with_name('history.py')))
    for split in ('replay','train'):
        manifest = read(OUT/(split+'.json'))
        index = (WIDE if split=='replay' else RUN/'data')/'index.json'
        assert manifest['index_sha256'] == sha(index)
        rows = {w['key']:w for w in read(index) if w['split']==split}
        assert set(rows)=={w['key'] for w in manifest['rows']}
        for item in manifest['rows']:
            key = item['key']
            row = rows[key]
            file = OUT/(key+'.npz')
            assert item['sha256'] == sha(file)
            folder = raw/row['folder']
            clocks,t,values = (np.load(folder/name,allow_pickle=False).ravel() for name in (CLOCK,CAN_TIME,CAN_VALUE))
            with np.load(file, allow_pickle=False) as p:
                assert set(p.files) == {'ids','speed','speed_time_s','rgb','times','vertical','cutoff_s','anchor'}
                ids, rgb = p['ids'], p['rgb']
                assert digest(rgb)==item['rgb_sha256'] and digest(p['vertical'])==item['vertical_sha256']
                anchor = row['anchor']
                assert anchor == p['anchor'] and clocks[anchor] == p['cutoff_s']
                assert (ids < row['ids'][0]).all() and (np.diff(ids)>0).all()
                assert np.array_equal(clocks[ids],p['times'])
                assert (p['times'] < clocks[anchor]).all()
                checks = []
                for off in range(-60,0,10):
                    i = anchor + off
                    if i < 0:
                        assert item['skipped_by_offset'][str(off)]=='before_segment'
                        continue
                    ix = np.flatnonzero(t <= clocks[i])
                    if not ix.size:
                        assert item['skipped_by_offset'][str(off)]=='no_valid_past_speed'
                        continue
                    j = ix[-1]
                    age = clocks[i]-t[j]
                    assert 0 <= age <= .1
                    results['max_can_age_ms'] = max(results['max_can_age_ms'],float(age*1000))
                    checks.append([i,t[j],values[j]])
                assert np.array_equal(np.asarray(checks), np.column_stack((ids,p['speed_time_s'],p['speed'])))
                results['windows'] += 1
                results['exposures'] += len(ids)
                if key in ('curve-01', 'right-00', 'dv1'):
                    raw_frames = decode(folder/'video.hevc',ids.tolist())
                    samples = [pixel_check(raw_frames[i],im,np.array(geo['Kwide']),np.array(geo['native']))
                               for i,im in zip(ids,rgb,strict=True)]
                    count = sum(s[0] for s in samples)
                    results['sample_pixels'] += count
                    results['checked_raw'].append(dict(key=key,pixels=count,max_channel_error=max(s[1] for s in samples)))
    return results


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    result = verify()
    output = OUT/'audit.json'
    if args.check or output.exists():
        assert read(output)==result
    else:
        with output.open('x') as f:
            f.write(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result)
