"""Ablations on all historically tracked windows. The generator has no label inputs."""
from contextlib import ExitStack
from statistics import mean
from unittest.mock import patch
from pathlib import Path
import torch
from V3.common import ROOT,read,sha,save,stamp
from V3.drive import Drive,replay_cases
from V3.flash import Renderer
from V3.memory import motion
from V3.memory.gate import CKPT,restore
from V3.memory.paths import RUN as PREV
from V3.turn.paths import PRIOR
from V3.turn.adapter import install
from . import objects,track_head
from .predict import RUN,predict,seal

def velocity(shot,raw,wide,grid,meta,head):
    with patch.object(motion,'extrapolate',objects.offsets):
        out,log=motion.compensate(shot,raw,wide,grid,meta)
    return out,log,None

def cutoff(image,box,flow,cx):
    return image[-1],dict(history=[])

def mean_strength():
    path=RUN/'trackfit/tracks.json'
    assert sha(path)==read(RUN/'trackfit/summary.json')['tracks_sha256']
    tr=read(path)
    return mean(mean(r['target'] for r in tr if r['route']==k) for k in sorted({q['route'] for q in tr}))

@torch.no_grad()
def main():
    t=stamp()
    torch.manual_seed(17)
    engine=Renderer()
    assert engine.identity==read(PRIOR/'predict-init.json')['model']
    driver=Drive()
    path=PREV/'fit/adapter.pt'
    assert sha(path)==read(PREV/'fit/summary.json')['sha256']
    state=torch.load(path,map_location='cpu',weights_only=True)
    rank=install(engine.dit)
    rank.load_state_dict(state['model'])
    rank.requires_grad_(False).eval()
    net=restore('cuda')
    rows={r['key']:r for r in replay_cases()}
    # Only past-only matches can trigger any of the four interventions.
    keys=[k for k in rows if read(RUN/'bound'/k/'result.json')['trace']['shared']['retrieval']['tracking']['proposals']]
    assert len(rows)==47 and keys
    val=mean_strength()
    print('controls',keys,val,'init',stamp()-t)
    for arm in ['velocity','taper','texture','constant']:
        driver.calls=0
        extra=('ablate.py','CONTROLS.md')
        code={**seal('object'),**{'V3/visibility/'+q:sha(Path(__file__).parent/q) for q in extra}}
        fixed=val if arm=='constant' else 0.
        ckpt=dict(sha256=sha(path),step=state['step'],gate_sha=sha(CKPT),fixed_strength=fixed)
        with ExitStack() as ctx:
            if arm=='velocity':ctx.enter_context(patch.object(objects,'project',velocity))
            if arm=='taper':ctx.enter_context(patch.object(objects,'appearance',cutoff))
            ctx.enter_context(patch.object(track_head,'score',lambda *_:fixed))
            for key in keys:predict(engine,driver,rows[key],net,code,ckpt,arm,None)
        assert all(sha(ROOT/file)==ident for file,ident in code.items())
        save(RUN/(arm+'-diagnostic.json'),dict(keys=keys,arm=arm,tuning=ckpt,code=code,partial=True))

if __name__=='__main__':main()
