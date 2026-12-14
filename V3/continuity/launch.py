"""Offline GPU replay. Task files choose named configurations, never labels or weights."""
import importlib,platform,sys,time,traceback,re
from pathlib import Path
import torch
from V3.common import ROOT,stamp,sha,save,read
from V3.flash import Renderer
from V3.drive import Drive,replay_cases
from V3.turn.paths import PRIOR
from V3.turn.adapter import install
from V3.memory.paths import RUN as MEMORY
from V3.memory.gate import restore,CKPT
from V3.visibility import track_head

RUN=ROOT/'runs/v3-continuity-20261214'

@torch.no_grad()
def main():
    torch.manual_seed(17)
    t=stamp()
    engine=Renderer()
    assert engine.identity==read(PRIOR/'predict-init.json')['model']
    driver=Drive()
    check=read(MEMORY/'fit/summary.json')
    path=MEMORY/'fit/adapter.pt'
    assert sha(path)==check['sha256']
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['step']==check['steps'] and state['epoch']==1
    adapter=install(engine.dit)
    adapter.load_state_dict(state['model'])
    adapter.requires_grad_(False).eval()
    net=restore('cuda')
    extra=track_head.restore()
    assert not any(p.requires_grad for p in engine.dit.parameters())
    ckpt=dict(sha256=sha(path),step=state['step'],gate_sha=sha(CKPT),track_sha=sha(track_head.CKPT))
    info=dict(model=engine.identity,init_s=stamp()-t,torch=str(torch.__version__),cuda=torch.version.cuda,
              python=platform.python_version(),device=torch.cuda.get_device_name(),args=sys.argv[1:],weights=ckpt)
    save(RUN/('init-'+str(time.time_ns())+'.json'),info)
    print('ready',info['init_s'])
    rows={r['key']:r for r in replay_cases()}
    assert len(rows)==47
    args=sys.argv[1:]
    for task in args:
        if task.startswith('wait-'):
            gate=RUN/(task+'.txt')
            for _ in range(1800):
                if gate.exists():break
                time.sleep(1)
            else:raise TimeoutError(task)
            task=gate.read_text().strip()
        if task=='finish':break
        assert re.fullmatch('[a-zA-Z0-9_]+',task)
        try:
            importlib.invalidate_caches()
            for name in list(sys.modules):
                if name.startswith('V3.continuity.'):del sys.modules[name]
            package=sys.modules['V3.continuity']
            for n,v in list(vars(package).items()):
                if getattr(v,'__name__','').startswith('V3.continuity.'):delattr(package,n)
            mod=importlib.import_module('.probe' if task=='probe' else '.predict',package='V3.continuity')
            driver.calls=0
            torch.cuda.reset_peak_memory_stats()
            mod.run(task,engine,driver,net,extra,ckpt,rows)
            print('finished',task,stamp()-t)
        except Exception:
            traceback.print_exc()
            if not args[0].startswith('wait-'):raise
            print('failed',task)
        torch.cuda.empty_cache()
if __name__=='__main__':main()
