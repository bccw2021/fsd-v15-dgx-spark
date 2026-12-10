"""Post-hoc long-shot diagnostic. Keep ray packets, V2 and frozen cross-frame heads."""
from .runtime import *
from .benchmark import CASES
class Scope(Engine):
    def condition(self,*args):
        cond,stats=super().condition(*args)
        # Historical corrections were trained on the newly revealed region.
        # Restore the native direction mask without changing any of the 720 ray channels.
        before=digest(cond[:,:,:1108])
        cond[:,:,-64:]*=1.-cond[:,:,1105:1106]
        assert digest(cond[:,:,:1108])==before
        stats.update(scope='outside directional overlap',rays=digest(cond[:,:,:720]),
                     active_details=int(cond[:,:,-64:].abs().sum(2).gt(0).sum()))
        return cond,stats
if __name__=='__main__':
    out=RUN/'scope';out.mkdir(exist_ok=True)
    m=Scope()
    # Bypass just the auxiliary, separately trained eight-frame pan residual.
    # The primary pose encoder and the reader's output mappings still run.
    h=m.model.net.pose_encoder.base.residual.register_forward_hook(lambda _m,_args,v:torch.zeros_like(v))
    try:
        for key in CASES:
            src,pose=key.split('-')
            folder=out/key/'scope'
            if (folder/'result.json').is_file():continue
            rec=m.run(src,pose,'cache',17,folder,offline=True)
            ref=read(RUN/key/'cache/result.json')
            assert all(ref[f]==rec[f] for f in ['input_sha','pose_sha','noise_sha','start_sha','feature_sha'])
            print(key,rec['seconds']['compute'],rec['detail']['active_details'],flush=True)
    finally:h.remove()
    save(out/'complete.json',dict(code=sha(Path(__file__)),env=m.provenance,sha={k:sha(out/k/'scope/result.json') for k in CASES}))
