"""Additional paired diagnostic. Reuse the trained V4 controller on the final step only."""
import sys,time
from .model import Model
from .predict import RUN,sources,ROOT,read,save,sha,replay_cases
def main():
    model=Model()
    if '--wait' in sys.argv:
        for _ in range(480):
            if (RUN/'late-ready').is_file(): break
            time.sleep(1)
        else:raise TimeoutError('schedule not ready')
    from .late_schedule import one
    code=sources(True)
    for name in ('late.py','late.sh','late_schedule.py','model.py','LATE.md'):
        code['V4/'+name]=sha(ROOT/'V4'/name)
    cases=replay_cases()
    keys=[r['key'] for r in cases]
    assert len(keys)==47 and keys==read(RUN/'v4-47.json')['keys']
    for row in cases:one(model.ctx,row,code)
    save(RUN/'late-47.json',dict(arm='late',keys=keys,code=code,
         records={k:sha(RUN/'late'/k/'result.json') for k in keys}))
if __name__=='__main__':main()
