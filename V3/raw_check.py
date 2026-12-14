"""Reopen native comma2k19 video for the four preselected preview windows. Host only."""
from pathlib import Path
import argparse
import numpy as np
from .evaluate import ROOT, JOINT, sha, read, checked_rgb, require
from V2.atlas_factor.prepare import av, cv2
from V2.atlas_views.inputs import observations, DATASET


def audit(root):
    snapshot=read(DATASET/'check.json')['snapshot']
    base=Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/snapshot/'raw_data'
    wide=ROOT/'runs/v2-camera-wide-20261213/wide'
    rows={r['key']:r for r in read(wide/'index.json')}
    out=[]
    for key in ('tr2','ts1','curve-04','curve-01'):
        row=rows[key]
        obs=observations(row['source'])
        folder=base/row['folder']
        movie=folder/'video.hevc'
        require(sha(movie)==row['video_sha256'],'changed video')
        a=row['anchor']
        ids=np.arange(a,a+17,2)
        t=np.load(folder/'global_pose/frame_times').ravel()
        err=np.abs((t[ids]-t[a])*1000.-np.arange(9)*100.)
        require(err.max()<=25. and np.array_equal(t[obs['ids']],obs['times']),key+' timing')
        selected=set(ids)|set(obs['ids'])
        raw={}
        native=np.array([[910.,0.,582.],[0.,910.,437.],[0.,0.,1.]])
        matrix=native@np.linalg.inv(obs['K'])
        with av.open(str(movie),format='hevc') as v:
            v.streams.video[0].thread_count=2
            for i,f in enumerate(v.decode(video=0)):
                if i in selected:
                    raw[i]=cv2.warpPerspective(f.to_ndarray(format='rgb24'),matrix,(448,256),
                                               flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                if i>=max(selected):
                    break
        require(np.array_equal([raw[i] for i in obs['ids']],obs['rgb']),key+' history')
        anchor,rgb=checked_rgb(root/key,read(root/key/'result.json'))
        target=np.stack([raw[i] for i in ids])
        require(np.array_equal(anchor,target[0]) and np.array_equal(target,np.load(JOINT/'truth'/(key+'.npy'))),key+' target')
        diff=rgb[1:].astype('float64')-target[1:]
        out.append(dict(key=key,clip=row['folder'],sha256=row['video_sha256'],history=16,targets=8,
                        max_dt_ms=float(err.max()),cutoff=a,psnr_db=(10*np.log10(255**2/np.mean(diff**2,axis=(1,2,3)))).tolist()))
        print(key,'all 16 history + 8 future frames match',flush=True)
    return out


if __name__=='__main__':
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument('replay',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    rows=audit(args.replay)
    dest=args.replay/'native.json'
    if args.check:
        require(read(dest)==rows,'raw records changed')
    else:
        dest.write_text(json.dumps(rows,indent=2)+'\n')
