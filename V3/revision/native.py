"""Build rotated references from the full raw frame. Never mounted as forecast input."""
from pathlib import Path
import numpy as np
from .paths import RUN,KEYS,OLD
from V3.common import ROOT,read,save,digest,sha
from V2.atlas_factor.prepare import av,cv2,NATIVE

def main():
    rows={r['key']:r for r in read(ROOT/'runs/v2-camera-wide-20261213/wide/index.json')}
    snap=read(ROOT/'runs/v2-pan-contrast-20261209/dataset/check.json')['snapshot']
    root=Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/snap/'raw_data'
    out=RUN/'references'
    out.mkdir(exist_ok=True)
    for key in KEYS:
        k=np.load(OLD/key/'K.npy')
        row=rows[key]
        path=root/row['folder']/'video.hevc'
        assert sha(path)==row['video_sha256']
        wanted=set(row['anchor']+np.arange(9)*2)
        imgs=[]
        with av.open(str(path),format='hevc') as stream:
            stream.streams.video[0].thread_count=2
            for j,f in enumerate(stream.decode(video=0)):
                if j in wanted:imgs.append(f.to_ndarray(format='rgb24'))
                if j==max(wanted):break
        assert len(imgs)==9
        gt=np.load(ROOT/'runs/v2-joint-20261213/truth'/(key+'.npy'))
        rec={}
        for delta in (0,-10,10):
            rgb=[]
            for img,angle in zip(imgs,np.linspace(0,delta,9),strict=True):
                # Rodrigues' formula and a camera homography independent of the model's ray code.
                rotation=cv2.Rodrigues(np.array([0.,np.deg2rad(angle),0.]))[0]
                M=NATIVE@rotation@np.linalg.inv(k)
                edges=M@np.array([[0,447,0,447],[0,0,255,255],[1,1,1,1]])
                xy=edges[:2]/edges[2:]
                assert np.all((xy>=0)&(xy<np.array([[1163],[873]])))
                rgb.append(cv2.warpPerspective(img,M,(448,256),flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))
            seq=np.stack(rgb)
            if delta==0:np.testing.assert_array_equal(seq,gt)
            rec[str(delta)]=digest(seq)
            np.save(out/f'{key}_{delta}.npy',seq)
        save(out/f'{key}.json',dict(sequence=rec,video=row['video_sha256'],folder=row['folder'],ids=sorted(map(int,wanted))))
        print('native verified',key,flush=True)
if __name__=='__main__':main()
