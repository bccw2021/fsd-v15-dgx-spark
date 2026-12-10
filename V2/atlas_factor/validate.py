"""Fixed held-out camera queries. Load the checkpoint without importing the teacher."""
from unittest.mock import patch
from .adapt import AdaptEngine, history, OUT
from .align import Calibrated
from .experiment import SAME
from V2.atlas_views.runtime import torch, read, save, sha, load
from V2.atlas_views import runtime

VAL=['f0-pan_left','f1-pan_right','p110-pan_right','p244-pan_left']
ARM=['both','aligned','adapted']

class InferenceHead(Calibrated):
    @property
    def reader(self):
        # The condition builder queries the same frozen reader before denoising.
        return self.original.reader


def run():
    engine=AdaptEngine()
    head=InferenceHead(engine.model.net.pose_encoder).cuda()
    engine.model.net.pose_encoder=head
    file=OUT/'training'/'step-24.pt'
    result=read(file.with_name('result.json'))
    assert sha(file)==result['checkpoints'][file.name]
    state=load(file)
    assert state['step']==24 and engine.provenance['weights']==state['config']['weights']
    assert not {k.split('-')[0] for k in state['config']['order']} & {k.split('-')[0] for k in VAL}
    head.delta.load_state_dict(state['adapter'],strict=True)
    head.requires_grad_(False).eval()
    save(OUT/'validation-env.json',dict(**engine.provenance,adapter=sha(file),cases=VAL))
    # run() uses the shared generator with a scoped source resolver.
    with patch.object(runtime,'observations',history):
        for j,key in enumerate(VAL):
            src,trajectory=key.split('-')
            for arm in ARM[j%3:]+ARM[:j%3]:
                dest=OUT/key/arm
                head.enabled=arm=='adapted'
                engine.aligned=arm!='both'
                meta=dest/'result.json'
                if not meta.exists():
                    rec=engine.run(src,trajectory,'cache',17,dest,offline=True)
                    rec.update(source=src,arm=arm,adapter=sha(file) if head.enabled else None,
                               unmodified_rays=True,aligned=engine.aligned,history_mask='outside')
                    save(meta,rec)
                rec=read(meta)
                assert rec['arm']==arm and rec['adapter']==(sha(file) if head.enabled else None)
                print(key,arm,round(rec['seconds']['total'],3),rec['rgb_sha'][:10],flush=True)
            a,b,c=[read(OUT/key/x/'result.json') for x in ARM]
            for field in SAME: assert a[field]==b[field]==c[field],field
            assert a['detail']['rays']==b['detail']['rays']==c['detail']['rays']
            assert a['condition_sha']!=b['condition_sha']==c['condition_sha']
            assert len({x['rgb_sha'] for x in (a,b,c)})==3
    save(OUT/'validation-complete.json',{k:{a:sha(OUT/k/a/'result.json') for a in ARM} for k in VAL})
if __name__=='__main__':run()
