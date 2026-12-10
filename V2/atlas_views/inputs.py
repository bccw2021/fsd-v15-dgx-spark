from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/v2-atlas-views-20261209'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def picture(p):
    with Image.open(p) as im:
        return np.array(ImageOps.fit(ImageOps.exif_transpose(im).convert('RGB'),(448,256),method=Image.Resampling.LANCZOS))
def prepare():
    src=ROOT/'runs/v2-pan-contrast-20261209/dataset'
    rows=json.loads((src/'index.json').read_text())
    d=RUN/'inputs';d.mkdir(exist_ok=True,parents=True)
    for name,key in [('day','tr2'),('night','ts1'),('nuscenes',None)]:
        if key:
            path=src/f'{key}.npz';row=next(r for r in rows if r['key']==key)
            assert sha(path)==row['sha256']
            with np.load(path) as z:
                obs=dict(rgb=z['history'],times=z['history_time_s'],speeds=z['history_speed_mps'],K=z['K'],ids=z['history_ids'])
                assert max(obs['ids'])==row['anchor'] and (z['history_speed_time_s']<=obs['times']).all()
            meta={'dataset':'comma2k19',**row}
        else:
            path=next((ROOT/'samples/surround').glob('*__CAM_FRONT__*.jpg'))
            obs=dict(rgb=picture(path)[None],times=np.zeros(1),K=default_K(),ids=np.zeros(1,int))
            meta=dict(dataset='nuScenes',view='CAM_FRONT',intrinsics='virtual horizontal FOV 38 degrees')
        np.savez(d/f'{name}.npz',**obs)
        Image.fromarray(obs['rgb'][-1]).save(d/f'{name}.png')
        meta.update(source=str(path.relative_to(ROOT)),file_sha256=sha(path),input_sha256=sha(d/f'{name}.npz'))
        (d/f'{name}.json').write_text(json.dumps(meta,indent=2)+'\n')
def default_K():
    f=224/np.tan(np.deg2rad(19))
    return np.array([[f,0,223.5],[0,f,127.5],[0,0,1.]])
def observations(source):
    if source in ('day','night','nuscenes'):
        p=RUN/'inputs'/f'{source}.npz'
        if sha(p)!=json.loads(p.with_suffix('.json').read_text())['input_sha256']:raise ValueError('input changed')
        with np.load(p) as z:return dict(z)
    return dict(rgb=picture(Path(source))[None],times=np.zeros(1),K=default_K(),ids=np.zeros(1,int))
if __name__=='__main__':prepare()
