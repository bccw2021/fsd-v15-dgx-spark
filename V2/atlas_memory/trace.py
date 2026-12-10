from .shared import D,OLD,VAL,read,sha
from .engine import MemoryEngine, history
from .attention_hook import capture
from V2.atlas_views.runtime import save, path, digest, torch

@torch.no_grad()
def run():
    root=D/'attention/gpu'
    engine=MemoryEngine()
    for key in VAL:
        src,traj=key.split('-')
        obs=history(src)
        z,e,f,d=engine.encode(obs)
        original=read(OLD/key/'both/result.json')
        assert original['start_sha']==digest(z) and original['feature_sha']==digest(f)
        for arm in ('base','memory'):
            engine.legacy=arm=='base'
            folder=root/key/arm
            with capture(engine,folder):
                cond,meta=engine.condition(obs,path(traj,61),e,f,d)
            if engine.legacy:
                assert digest(cond)==original['condition_sha']
            else:
                engine.store_maps(key)
            save(folder/'info.json',dict(condition=digest(cond),trace=sha(folder/'trace.npz'),arm=arm,details=meta))
            print(key,arm,digest(cond)[:14],flush=True)
if __name__=='__main__':run()
