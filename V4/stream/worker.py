"""Single offline worker. A command file selects a registered experiment, never a shell."""
import sys, time, platform, importlib, traceback
from pathlib import Path
import torch
from V3.common import ROOT, save, sha, stamp
from V3.memory import gate
from V4.region.replay import Model

RUN = ROOT/'runs/v4-stream-20261221'

def main():
    t=stamp()
    model=Model()
    model.gate=gate.restore('cuda')
    info=dict(device=torch.cuda.get_device_name(),python=platform.python_version(),
              torch=str(torch.__version__),cuda=torch.version.cuda,renderer=model.ctx.engine.identity,
              init_seconds=stamp()-t,argv=sys.argv,
              sources={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(__file__).with_name('PLAN.md'),gate.CKPT)})
    save(RUN/f'init-{time.time_ns()}.json',info)
    print('ready',info['init_seconds'],flush=True)
    for task in sys.argv[1:]:
        if task.startswith('wait-'):
            file=RUN/task
            for _ in range(1200):
                if file.is_file() and file.read_text().strip():break
                time.sleep(1)
            else:break
            task=file.read_text().strip()
        if task=='end':break
        print('begin',task,flush=True)
        try:
            start=stamp()
            importlib.invalidate_caches()
            for n in list(sys.modules):
                if n.startswith('V4.stream.') and not n.endswith('.worker'):del sys.modules[n]
            name,*args=task.split()
            if name not in {'trial','measure','profile','bench','check'}:raise ValueError(name)
            importlib.import_module('V4.stream.'+name).run(model,*args)
            print('finished',task,round(stamp()-start,3),flush=True)
        except Exception:
            traceback.print_exc()
            print('failed',task,flush=True)
        torch.cuda.empty_cache()
if __name__=='__main__':main()
