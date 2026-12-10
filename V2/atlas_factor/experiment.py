"""Two independent condition switches on a frozen, bit-checked long-shot engine."""
from pathlib import Path
import argparse, shutil
from V2.atlas_views.runtime import Engine, ROOT, RUN, sha, read, digest, save, torch, np
from V2.atlas_views.benchmark import CASES

OUT=ROOT/'runs/v2-atlas-factor-20261209'
REVERSE=[x.replace('left','@').replace('right','left').replace('@','right') for x in CASES]
FLAGS={'base':(False,False),'no_pan':(True,False),'outside':(False,True),'both':(True,True)}
SAME=('input_sha','start_sha','pose_sha','noise_sha','feature_sha','seed','history','indices','fps','trace')
def guard(cond,mask):
    if cond.shape[2]!=1172: raise ValueError(cond.shape)
    original=digest(cond[:,:,:1108])
    if mask:
        cond[:,:,-64:]*=1.-cond[:,:,1105:1106]
    assert original==digest(cond[:,:,:1108])
    return dict(rays=digest(cond[:,:,:720]),base_condition=original,
                detail_nonzero=int(cond[:,:,-64:].abs().sum(2).gt(0).sum()))

class Experiment(Engine):
    def condition(self,*args):
        cond,stats=super().condition(*args)
        stats.update(guard(cond,self.outside))
        return cond,stats
    def shot(self,key,arm,dest):
        bypass,self.outside=FLAGS[arm]
        count=[]
        def hook(m,x,y):
            count.append(1)
            return torch.zeros_like(y) if bypass else y
        handle=self.model.net.pose_encoder.base.residual.register_forward_hook(hook)
        try:
            data=self.run(*key.split('-'),'cache',17,dest,offline=True)
        finally:
            handle.remove()
        assert count
        save(dest/'switch.json',dict(arm=arm,bypass=bypass,outside=self.outside,calls=len(count)))
        return data

def reuse():
    known=read(RUN/'complete.json')
    prior=read(RUN/'scope/complete.json')
    for key in CASES:
        for arm,src,expected in [('base',RUN/key/'cache',known[key]['cache']),('both',RUN/'scope'/key/'scope',prior['sha'][key])]:
            dest=OUT/key/arm
            dest.mkdir(exist_ok=True,parents=True)
            assert sha(src/'result.json')==expected
            for name in ('rgb.npy','poses.npy','K.npy','internal_poses.npy','result.json'):
                if not (dest/name).exists():shutil.copyfile(src/name,dest/name)
                assert sha(src/name)==sha(dest/name)
            save(dest/'origin.json',dict(path=str(src.relative_to(ROOT)),result_sha=expected))
def compare(key,arm,out):
    original=read(OUT/key/'base/result.json')
    rec=read(out/'result.json')
    for k in SAME:assert original[k]==rec[k],(key,arm,k)
    ref='both' if FLAGS[arm][1] else 'base'
    if (OUT/key/ref/'result.json').exists():
        assert rec['condition_sha']==read(OUT/key/ref/'result.json')['condition_sha']
    assert digest(np.load(out/'rgb.npy'))==rec['rgb_sha']
    print(key,arm,round(rec['seconds']['total'],3),rec['rgb_sha'][:12],flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reverse',choices=['outside','both','no_pan'])
    args=p.parse_args()
    reuse()
    engine=Experiment()
    old=read(RUN/'environment.json')
    assert engine.provenance['weights']==old['weights']
    for name,sig in old['code'].items():assert sha(ROOT/'V2/atlas_views'/name)==sig
    label='reverse' if args.reverse else 'primary'
    save(OUT/(label+'-env.json'),dict(**engine.provenance,experiment=sha(Path(__file__)),reverse=args.reverse))
    if not args.reverse:
        for arm in ('base','both'):
            check=OUT/'replay'/arm
            if not (check/'result.json').is_file():engine.shot(CASES[0],arm,check)
            before=read(OUT/CASES[0]/arm/'result.json');after=read(check/'result.json')
            for k in (*SAME,'condition_sha','latent_sha','rgb_sha'):assert before[k]==after[k],(arm,k)
            print('exact replay',arm,flush=True)
    cases=REVERSE if args.reverse else CASES
    arms=['base',args.reverse] if args.reverse else ['no_pan','outside']
    for i,key in enumerate(cases):
        for arm in (arms if i%2==0 or args.reverse else arms[::-1]):
            folder=OUT/key/arm
            if not (folder/'result.json').exists():engine.shot(key,arm,folder)
            compare(key,arm,folder)
    save(OUT/(label+'-complete.json'),{key:{a:sha(OUT/key/a/'result.json') for a in (arms if args.reverse else FLAGS)} for key in cases})
if __name__=='__main__':main()
