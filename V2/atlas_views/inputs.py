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
DATASET=ROOT/'runs/v2-pan-contrast-20261209/dataset'
HEAD_RUN=ROOT/'runs/v2-heading-20261213'
CURVES=HEAD_RUN/'dataset'


def data_dir(key):
    return CURVES if key.startswith('curve-') else DATASET


# 数据集文件用 history_* 命名，推理接口用 rgb/times/speeds/ids。
DATASET_FIELDS={'rgb':'history','ids':'history_ids','times':'history_time_s','speeds':'history_speed_mps'}
def dataset(key):
    rows={r['key']:r for r in json.loads((data_dir(key)/'index.json').read_text())}
    if key not in rows:raise ValueError(f'unknown dataset clip {key}')
    row=rows[key];p=data_dir(key)/f'{key}.npz'
    if not p.is_file():raise FileNotFoundError(p)
    if sha(p)!=row['sha256']:raise ValueError(f'dataset clip {key} changed')
    with np.load(p) as z:
        raw={k:z[k] for k in (*DATASET_FIELDS.values(),'K','history_speed_time_s')}
    obs={k:raw[v] for k,v in DATASET_FIELDS.items()}
    obs['K']=raw['K']
    if int(max(obs['ids']))!=row['anchor']:raise ValueError(f'dataset clip {key} anchor mismatch')
    if not (raw['history_speed_time_s']<=obs['times']).all():raise ValueError(f'dataset clip {key} speed times exceed history')
    return obs


def speed_age(source, obs):
    """Verify the actual cutoff sample against the original CAN history only."""
    if source in ('day','night'):
        row=json.loads((RUN/'inputs'/f'{source}.json').read_text())
    elif isinstance(source,str) and source.startswith('ds-'):
        row=next(r for r in json.loads((data_dir(source[3:])/'index.json').read_text()) if r['key']==source[3:])
    else:
        raise ValueError('该来源没有实测车速。')
    clip=data_dir(row['key'])/(row['key']+'.npz')
    if sha(clip)!=row['sha256']:
        raise ValueError('原始车速记录有变动。')
    with np.load(clip,allow_pickle=False) as z:
        for field in ('ids','times','speeds'):
            if obs[field][-1] != z[DATASET_FIELDS[field]][-1]:
                raise ValueError('截止帧与车速记录不匹配。')
        age = float(obs['times'][-1]-z['history_speed_time_s'][-1])
    if not 0 <= age <= .1:
        raise ValueError('截止车速晚于输入帧或已超过 0.1 秒。')
    return age


def observations(source):
    if isinstance(source,str) and source.startswith('ds-'):
        return dataset(source[3:])
    if source in ('day','night','nuscenes'):
        p=RUN/'inputs'/f'{source}.npz'
        if sha(p)!=json.loads(p.with_suffix('.json').read_text())['input_sha256']:raise ValueError('input changed')
        with np.load(p) as z:return dict(z)
    return dict(rgb=picture(Path(source))[None],times=np.zeros(1),K=default_K(),ids=np.zeros(1,int))
if __name__=='__main__':prepare()
