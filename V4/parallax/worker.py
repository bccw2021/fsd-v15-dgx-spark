"""Single-tenant offline replay with fixed entry points, no attached network."""
from importlib import import_module, invalidate_caches
import platform
import sys
import time
import traceback
import torch
from V3.common import ROOT, stamp, sha, save
from V3.memory import gate
from V4.region.replay import Model

RUN=ROOT/'runs/v41c-depth-20261230'


def main():
    start=stamp()
    model=Model()
    model.gate=gate.restore('cuda')
    info=dict(device=torch.cuda.get_device_name(), python=platform.python_version(),
              torch=str(torch.__version__), cuda=torch.version.cuda, renderer=model.ctx.engine.identity,
              init_seconds=stamp()-start, argv=sys.argv, gate_sha256=sha(gate.CKPT))
    save(RUN/f'init-{time.time_ns()}.json',info)
    print('ready',info['init_seconds'],flush=True)
    failed=False
    for cmd in sys.argv[1:]:
        if cmd.startswith('wait-'):
            path=RUN/cmd
            for _ in range(1800):
                if path.is_file() and path.read_text().strip():break
                time.sleep(1)
            else:break
            cmd=path.read_text().strip()
        if cmd=='end':break
        print('begin',cmd,flush=True)
        try:
            invalidate_caches()
            for name in list(sys.modules):
                if name.startswith('V4.parallax.') and name!='V4.parallax.worker':del sys.modules[name]
            start=stamp()
            action,*args=cmd.split()
            if action not in ('replay','timing','probe'):raise ValueError(action)
            import_module('V4.parallax.'+action).run(model,*args)
            print('finished',cmd,stamp()-start,flush=True)
        except Exception:
            failed=True
            traceback.print_exc()
        torch.cuda.empty_cache()
    if failed:sys.exit(1)

if __name__=='__main__':
    main()
