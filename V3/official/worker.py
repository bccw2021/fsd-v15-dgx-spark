"""One offline GPU process. No model writes, network or production service."""
import sys, time, importlib, traceback, re, platform, json
from pathlib import Path
from types import SimpleNamespace
import torch
from V3.common import stamp,read,sha,save,ROOT
from V3.flash import Renderer
from V3.drive import Drive
from V3.memory.gate import restore,CKPT
from V3.memory.paths import RUN as MEMORY
from V3.visibility import track_head
from V3.turn.adapter import install
RUN=ROOT/'runs/v3-official-20261214'
@torch.no_grad()
def main():
    torch.manual_seed(17)
    start=stamp()
    e=Renderer()
    d=Drive()
    f=MEMORY/'fit/adapter.pt'
    assert sha(f)==read(MEMORY/'fit/summary.json')['sha256']
    s=torch.load(f,map_location='cpu',weights_only=True)
    a=install(e.dit)
    a.load_state_dict(s['model'])
    a.requires_grad_(False).eval()
    ctx=SimpleNamespace(e=e,d=d,net=restore('cuda'),extra=track_head.restore(),cache={})
    assert not any(p.requires_grad for p in e.dit.parameters())
    tuning=dict(sha256=sha(f),step=s['step'],gate_sha=sha(CKPT),track_sha=sha(track_head.CKPT))
    assert tuning==read(ROOT/'runs/v3-reentry-20261214/anchor-complete.json')['tuning']
    init=dict(engine=e.identity,elapsed=stamp()-start,torch=str(torch.__version__),python=platform.python_version(),
              cuda=torch.version.cuda,device=torch.cuda.get_device_name(),tuning=tuning)
    save(RUN/('init-'+str(time.time_ns())+'.json'),init)
    print('ready',init['elapsed'],flush=True)
    for name in sys.argv[1:]:
        if name.startswith('wait-'):
            path=RUN/(name+'.txt')
            for _ in range(1800):
                if path.exists() and path.read_text().strip():break
                time.sleep(1.)
            else:break
            name=path.read_text().strip()
        if name=='finish':break
        assert re.fullmatch('[a-z0-9_]+',name)
        try:
            importlib.invalidate_caches()
            for k in list(sys.modules):
                if k.startswith('V3.official.') and k!='V3.official.upstream':del sys.modules[k]
            t=stamp()
            importlib.import_module('.experiment',package='V3.official').run(ctx,name)
            print('finished',name,stamp()-t,flush=True)
        except Exception:
            traceback.print_exc()
            print('failed',name,flush=True)
        torch.cuda.empty_cache()
if __name__=='__main__':main()
