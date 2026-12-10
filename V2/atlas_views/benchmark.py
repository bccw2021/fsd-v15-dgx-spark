from .runtime import *
from .schedule import ARMS
CASES=['day-pan_left','night-pan_right','day-orbit_left','night-orbit_right']
if __name__=='__main__':
    engine=Engine()
    source={p.name:sha(p) for p in Path(__file__).parent.glob('*.py') if p.stem in ('runtime','geometry','detail','schedule','inputs','benchmark')}
    save(RUN/'environment.json',dict(**engine.provenance,code=source))
    # Warm up separately. This includes a direct equality check against upstream.
    if not (RUN/'warmup/result.json').exists():
        engine.run('day','pan_left','original',17,RUN/'warmup',offline=True,reference=True)
    for j,key in enumerate(CASES):
        source,motion=key.split('-');arms=list(ARMS)
        for a in arms[j:]+arms[:j]:
            out=RUN/key/a
            if (out/'result.json').exists():continue
            print('Begin',key,a,flush=True)
            m=engine.run(source,motion,a,17,out,offline=True)
            print(key,a,m['seconds'],m['trace']['inactive_nonzero_t'],m['rgb_sha'][:10],flush=True)
    save(RUN/'complete.json',{c:{a:sha(RUN/c/a/'result.json') for a in ARMS} for c in CASES})
