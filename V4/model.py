"""Read-only inference on a local front-camera replay key. No evaluation labels."""
import argparse
import json
from types import SimpleNamespace
from threading import Lock
import numpy as np
import torch
from V3.common import read,sha,digest,stamp,ROOT
from V3.drive import Drive,replay_cases
from V3.flash import Renderer
from V3.turn.adapter import install as install_frozen
from V3.memory.paths import RUN as MEMORY
from V3.visibility import track_head
from .control import install
from .predict import generate,FIT,RUN

# Legacy geometry routines use scoped function overrides. Serialize the whole
# request across Model instances, not just the denoiser.
_SERIAL=Lock()

class Model:
    """Frozen single-camera replay model. Load once, call predict serially."""
    def __init__(self):
        torch.manual_seed(17)
        meta=read(FIT.parent/'summary.json')
        if sha(FIT)!=meta['sha256']:raise RuntimeError('controller digest mismatch')
        snap=torch.load(FIT,map_location='cpu',weights_only=True)
        if snap['step']!=32 or snap['epoch']!=1:raise RuntimeError('incomplete controller')
        for f,h in snap['config']['files'].items():
            if sha(ROOT/f)!=h:raise RuntimeError('dependency changed '+f)
        engine=Renderer()
        old=torch.load(MEMORY/'fit/adapter.pt',weights_only=True,map_location='cpu')
        install_frozen(engine.dit).load_state_dict(old['model'])
        cam=install(engine)
        cam.extra.load_state_dict(snap['model'],strict=True)
        cam.eval().requires_grad_(False)
        self.ctx=SimpleNamespace(engine=engine,driver=Drive(),tracks=track_head.restore())
        self.cases={r['key']:r['source'] for r in replay_cases()}
        self.sha256=meta['sha256']

    @torch.no_grad()
    def predict(self,key):
        """Return the current reconstruction separately from eight RGB predictions."""
        if key not in self.cases:raise KeyError('not an indexed replay key: '+key)
        with _SERIAL:
            start=stamp()
            shot=self.ctx.driver.predict(self.cases[key],seed=17)
            frames,trace,seconds,_,_,_,end=generate(self.ctx,shot)
            assert shot.driver['key']==key
            seconds['observed_pipeline']=end-start
            seconds['total']=end-start+seconds['detector_cpu']
            return dict(current_rgb=frames[0],future_rgb=frames[1:],driver=shot.driver,
                        seconds=seconds,trace=trace,checkpoint=self.sha256)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+')
    p.add_argument('--verify',action='store_true',help='After inference, compare with saved replay hashes')
    args=p.parse_args()
    model=Model()
    for key in args.keys:
        r=model.predict(key)
        rgb=np.concatenate((r['current_rgb'][None],r['future_rgb']))
        if args.verify:
            rec=read(RUN/'v4'/key/'result.json')
            assert digest(rgb)==rec['rgb_sha256'] and r['trace']['source_sha256']==rec['trace']['source_sha256']
            assert r['trace']['latent_sha256']==rec['trace']['latent_sha256']
            assert r['trace']['control']['delta_sha']==rec['trace']['control']['delta_sha']
        print(json.dumps(dict(key=key,verified=args.verify,controller=r['checkpoint'],rgb_sha=digest(rgb),
               future_shape=list(r['future_rgb'].shape),seconds=r['seconds'])),flush=True)

if __name__=='__main__':main()
