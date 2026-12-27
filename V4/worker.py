"""Load frozen dependencies once. Run only explicit V4 stages, offline."""
import importlib,sys,time,traceback,platform
from types import SimpleNamespace
import torch
from V3.common import ROOT,read,save,sha,stamp
from V3.flash import Renderer
from V3.drive import Drive
from V3.turn.adapter import install
from V3.visibility import track_head
from V3.memory.paths import RUN as MEMORY

RUN=ROOT/'runs/v4-control-20261214'
def start():
    torch.manual_seed(17)
    t=stamp()
    engine=Renderer()
    driver=Drive()
    file=MEMORY/'fit/adapter.pt'
    assert sha(file)==read(MEMORY/'fit/summary.json')['sha256']
    base=install(engine.dit)
    base.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['model'])
    base.requires_grad_(False).eval()
    tracks=track_head.restore()
    assert all(not p.requires_grad for m in (engine.dit,engine.image,engine.vae,driver.encoder.model,tracks) for p in m.parameters())
    ctx=SimpleNamespace(engine=engine,driver=driver,tracks=tracks)
    init=dict(device=torch.cuda.get_device_name(),python=platform.python_version(),torch=str(torch.__version__),
        cuda=torch.version.cuda,renderer=engine.identity,init_seconds=stamp()-t,
        hashes={str(p.relative_to(ROOT)):sha(p) for p in [file,track_head.CKPT,ROOT/'V4/PLAN.md',ROOT/'V4/worker.py']})
    save(RUN/('init-'+str(time.time_ns())+'.json'),init)
    print('ready',init['init_seconds'],flush=True)
    for task in sys.argv[1:]:
        if task.startswith('wait'):
            src=RUN/task
            for _ in range(2400):
                if src.exists() and src.read_text().strip():break
                time.sleep(1.)
            else:break
            task=src.read_text().strip()
        if task=='end':break
        assert task in ['zero','v4','fit','smoke']
        importlib.invalidate_caches()
        for name in list(sys.modules):
            if name.startswith('V4.'):del sys.modules[name]
        try:
            t=stamp()
            importlib.import_module('V4.'+('train' if task=='fit' else 'predict')).run(ctx,task)
            print('finished',task,stamp()-t,flush=True)
        except Exception:
            traceback.print_exc()
            print('failed',task,flush=True)
        torch.cuda.empty_cache()
if __name__=='__main__':start()
