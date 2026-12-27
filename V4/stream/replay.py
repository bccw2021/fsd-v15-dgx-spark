"""Read-only forecasts on frozen observation windows, with optional post-hoc checks."""
import argparse
import json
from .rolling import LOCK as _serial
import numpy as np
from V3.common import read,stamp,digest
from V4.recover.replay import Model as Cruise
from .worker import RUN
from .measure import ARMS,sources
from .engine import forecast, slots



class Model(Cruise):
    def __init__(self):
        super().__init__()
        slots(self)

    def predict(self,key,arm='fast',emit=None):
        if arm not in ARMS or (emit is not None and arm=='base'):
            raise ValueError('only fast accepts a batch callback')
        with _serial:
            m,d,rgb,*_=forecast(self,key,*ARMS[arm],emit=emit)
        assert digest(rgb)==m['rgb_sha256']
        return dict(arm=arm,meta=m,driver=d,current_rgb=rgb[0],future_rgb=rgb[1:])

def verify(key,p):
    arm=p['arm']
    folder=RUN/arm/key
    expected=read(folder/'result.json')
    m=p['meta']
    assert expected['code']==sources()
    for field in ('input_sha256','wide_sha256','seed','history','cutoff','draft_sha256','rgb_sha256','steps'):
        assert expected[field]==m[field],(key,arm,field)
    for field in ('method','source_sha256','target_c2w_m','noise_sha256','camera_hashes','latent_sha256','control'):
        assert expected['trace'][field]==m['trace'][field],(key,arm,field)
    driver=read(folder/'driver.json')
    for name in driver:
        if name not in ('at','shared'):
            assert driver[name]==p['driver'][name],(key,arm,name)
    assert driver['shared']['sha256']==p['driver']['shared']['sha256']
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
        for arm in (['fast','base','fast'] if args.compare else ['fast']):
            packets=[]
            p=model.predict(key,arm,emit=(lambda i,b:packets.append((i,b))) if arm=='fast' else None)
            if arm=='fast':
                assert [i for i,b in packets]==[1,5]
                assert np.array_equal(np.concatenate([b for i,b in packets]),p['future_rgb'])
            if args.verify:verify(key,p)
            m=p['meta']
            print(json.dumps(dict(key=key,arm=arm,verified=args.verify,
                  rgb_sha256=m['rgb_sha256'],steps=m['steps'],seconds=m['seconds'])),flush=True)

if __name__=='__main__':main()
