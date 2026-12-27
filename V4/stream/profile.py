"""Isolate codec variants from one live Cruise forward. Never load reference pixels as input."""
from unittest.mock import patch
from pathlib import Path
import torch,numpy as np
from V3 import codec
from V3.common import read,save,sha,digest,stamp
from V4.recover.predict import generate
from V4.recover.worker import RUN as PREV
from . import wan
from .worker import RUN

@torch.no_grad()
def run(model,name='wan',*modes):
    path=RUN/(name+'.json')
    assert not path.exists()
    rows=[]
    for k in ('tr2','curve-05','curve-07'):
        cache={}
        decode,encode=codec.decode,codec.encode
        def tap_encode(m,x):
            cache['draft']=x
            out=encode(m,x)
            cache['src']=out
            return out
        def tap_decode(m,z):
            cache['z']=z
            return decode(m,z)
        with patch.object(codec,'decode',tap_decode),patch.object(codec,'encode',tap_encode):
            meta,_,rgb,*_=generate(model,'cruise',model.cases[k])
        prev=read(PREV/'cruise'/k/'result.json')
        print('control',k,meta['rgb_sha256']==prev['rgb_sha256'],meta['seconds'],flush=True)
        baseline=dict(seconds=meta['seconds'],rgb=meta['rgb_sha256'],matches=meta['rgb_sha256']==prev['rgb_sha256'])
        vae=model.ctx.engine.vae
        for mode in modes or wan.MODES:
            info={}
            packets=[]
            start=stamp()
            with wan.apply(model,mode,info,lambda first,batch:packets.append((first,batch))):
                src=codec.encode(vae,cache['draft'])
                out=codec.decode(vae,cache['z'])
            t=stamp()-start
            if mode!='base':
                assert [a for a,_ in packets]==[1,5] and np.array_equal(np.concatenate([x for _,x in packets]),out[1:])
            info.update(key=k,src_diff=int((src!=cache['src']).sum()),rgb_diff=int(np.count_nonzero(out!=rgb)),
                        wall=t,reference=baseline,src_hash=digest(src),rgb_hash=digest(out))
            rows.append(info)
            print(k,mode,info['src_diff'],info['rgb_diff'],*[round(info[field],4) for field in ('encode_s','first4_s','decode_s','wall')],flush=True)
    save(path,dict(rows=rows,script=sha(__file__),wan=sha(wan.__file__)))
