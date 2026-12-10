"""Paired V2 long shots with a frozen reader and an optional masked generator delta."""
import shutil
from unittest.mock import patch
from .shared import OLD, D, VAL, SEEDS, read, sha, arm
from .engine import MemoryEngine, history, rt, torch
from V2.atlas_factor.experiment import SAME


def reuse():
    sources=read(OLD/'validation-complete.json')
    for key in VAL:
        old=OLD/key/'both'
        assert sha(old/'result.json')==sources[key]['both']
        dest=D/key/'base'
        dest.mkdir(exist_ok=True,parents=True)
        for name in ('result.json','rgb.npy','poses.npy','K.npy'):
            if not (dest/name).exists():shutil.copyfile(old/name,dest/name)
            assert sha(old/name)==sha(dest/name)
    for name in ('inputs','wide'):
        directory=D/name
        directory.mkdir(exist_ok=True)
        files=[k.split('-')[0]+('.npz' if name=='inputs' else '.png') for k in VAL]
        if name=='inputs':files+=['manifest.json']
        for file in files:
            src=OLD/name/file
            if not (directory/file).exists():shutil.copyfile(src,directory/file)
            assert sha(directory/file)==sha(src)

def main():
    reuse()
    engine=MemoryEngine()
    state=read(D/'training/result.json')
    ck=D/'training/step-24.pt'
    assert sha(ck)==state['sha'][ck.name]
    payload=rt.load(ck)
    assert payload['config']['weights']==engine.provenance['weights']
    head=engine.model.net.pose_encoder
    head.delta.load_state_dict(payload['delta'],strict=True)
    head.requires_grad_(False).eval()
    rt.save(D/'validation-env.json',dict(**engine.provenance,adapter=sha(ck),seeds=SEEDS,cases=VAL))
    with patch.object(rt,'observations',history):
        engine.legacy=True
        head.enabled=False
        replay=D/'replay'
        if not (replay/'result.json').exists():
            engine.run(*VAL[0].split('-'),'cache',17,replay,offline=True)
        a=read(replay/'result.json')
        b=read(D/VAL[0]/'base/result.json')
        for k in (*SAME,'rgb_sha','condition_sha','latent_sha'):assert a[k]==b[k],k
        print('base replay equal',flush=True)
        engine.legacy=False
        for s,seed in enumerate(SEEDS):
            for j,key in enumerate(VAL):
                source,traj=key.split('-')
                trace=read(D/'attention/gpu'/key/'memory/info.json')
                base=read(D/key/'base/result.json')
                names=['memory','fill']
                for name in (names if (j+s)%2==0 else names[::-1]):
                    dest=D/key/arm(name,seed)
                    head.enabled=name=='fill'
                    if not (dest/'ready.json').is_file():
                        rec=engine.run(source,traj,'cache',seed,dest,offline=True)
                        assert rec['condition_sha']==trace['condition']
                        assert rec['detail']['rays']==base['detail']['rays']
                        rec.update(source=source,variant=name,route_file=engine.store_maps(key),
                                   adapter=sha(ck) if head.enabled else None)
                        rt.save(dest/'result.json',rec)
                        rt.save(dest/'ready.json',dict(record=sha(dest/'result.json')))
                    rec=read(dest/'result.json')
                    assert sha(dest/'result.json')==read(dest/'ready.json')['record']
                    assert rec['seed']==seed and rec['variant']==name
                    assert rec['adapter']==(sha(ck) if name=='fill' else None)
                    assert rec['condition_sha']==trace['condition']
                    for k in SAME:
                        if seed==17 or k not in ('seed','noise_sha'):
                            assert rec[k]==base[k],(key,name,k)
                    print(key,name,seed,round(rec['seconds']['total'],3),rec['rgb_sha'][:12],flush=True)
                rows=[read(D/key/arm(x,seed)/'result.json') for x in names]
                assert rows[0]['noise_sha']==rows[1]['noise_sha'] and rows[0]['rgb_sha']!=rows[1]['rgb_sha']
            rt.save(D/f'seed-{seed}.json',{key:{n:sha(D/key/arm(n,seed)/'result.json') for n in names} for key in VAL})
    rt.save(D/'validation-complete.json',{str(seed):sha(D/f'seed-{seed}.json') for seed in SEEDS})
if __name__=='__main__':main()
