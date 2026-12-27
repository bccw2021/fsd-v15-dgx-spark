"""Read-only, single-worker V4 replay. The adaptive option is the frozen baseline."""
import argparse
import json
from threading import Lock
import numpy as np
from V3.common import read,stamp,digest
from V3.memory import gate
from V4.region.replay import Model as Regional
from V4.trace.worker import RUN as BEFORE
from V4.trace.predict import forecast
from .worker import RUN
from .predict import generate,files

# Generation installs scoped hooks, so do not run other variants on this worker.
_serial=Lock()

class Model(Regional):
    def __init__(self):
        super().__init__()
        self.gate=gate.restore('cuda')

    def predict(self,key,arm='cruise'):
        with _serial:
            if arm=='adaptive':
                m,d,rgb,*_=forecast(self,self.cases[key],arm)
            elif arm=='cruise':
                m,d,rgb,*_=generate(self,arm,self.cases[key])
            else:
                raise ValueError('choose cruise or adaptive')
        assert digest(rgb)==m['rgb_sha256']
        return dict(arm=arm,meta=m,driver=d,current_rgb=rgb[0],future_rgb=rgb[1:])

def verify(key,p):
    arm=p['arm']
    folder=(BEFORE if arm=='adaptive' else RUN)/arm/key
    expected=read(folder/'result.json')
    m=p['meta']
    if arm=='cruise':assert expected['code']==files(arm)
    for field in ('input_sha256','wide_sha256','seed','history','cutoff','draft_sha256','rgb_sha256','steps'):
        assert expected[field]==m[field],(key,arm,field)
    for field in ('method','source_sha256','target_c2w_m','noise_sha256','camera_hashes','latent_sha256','control'):
        assert expected['trace'][field]==m['trace'][field],(key,arm,field)
    stored=np.load(folder/'rgb.npy',allow_pickle=False)
    assert np.array_equal(stored[0],p['current_rgb']) and np.array_equal(stored[1:],p['future_rgb'])

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('keys',nargs='+')
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--compare',action='store_true')
    args=cli.parse_args()
    t=stamp()
    model=Model()
    print('initialization_s',stamp()-t)
    for key in args.keys:
        for arm in (['cruise','adaptive','cruise'] if args.compare else ['cruise']):
            p=model.predict(key,arm)
            if args.verify:verify(key,p)
            m=p['meta']
            print(json.dumps(dict(key=key,arm=arm,verified=args.verify,
                  rgb_sha256=m['rgb_sha256'],steps=m['steps'],seconds=m['seconds'])),flush=True)

if __name__=='__main__':main()
