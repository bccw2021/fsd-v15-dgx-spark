"""Resident, offline model. Each permitted arm gets an independent complete replay."""
import importlib
import platform
import sys
import time
from pathlib import Path

import torch
from V3.common import ROOT, stamp, sha, save, read
from V3.flash import Renderer
from V3.drive import Drive, replay_cases
from V3.revision.paths import KEYS
from V3.turn.paths import PRIOR
from V3.turn.adapter import install
from V3.memory.paths import RUN as PREV
from V3.memory.gate import restore, CKPT

RUN=ROOT/'runs/v3-visibility-20261214'

@torch.no_grad()
def main():
    args=sys.argv[1:]
    assert args
    t=stamp()
    torch.manual_seed(17)
    engine=Renderer()
    assert engine.identity==read(PRIOR/'predict-init.json')['model']
    driver=Drive()
    manifest=read(PREV/'fit/summary.json')
    path=PREV/'fit/adapter.pt'
    assert sha(path)==manifest['sha256']
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['step']==manifest['steps'] and state['epoch']==1
    rank=install(engine.dit)
    rank.load_state_dict(state['model'])
    rank.requires_grad_(False).eval()
    net=restore('cuda')
    assert not any(p.requires_grad for p in engine.dit.parameters())
    base=dict(sha256=sha(path),step=state['step'],gate_sha=sha(CKPT))
    info=dict(model=engine.identity,init_s=stamp()-t,torch=str(torch.__version__),cuda=torch.version.cuda,
              python=platform.python_version(),device=torch.cuda.get_device_name(),args=args)
    save(RUN/('init-'+str(time.time_ns())+'.json'),info)
    print('ready',info['init_s'])
    rows={r['key']:r for r in replay_cases()}
    order=list(dict.fromkeys((*KEYS,*rows)))
    assert len(order)==47
    for task in args:
        arm=task.removeprefix('wait-')
        assert arm.isidentifier()
        if arm!=task:
            for _ in range(1800):
                if (RUN/('ready-'+arm)).is_file():break
                if (RUN/('skip-'+arm)).is_file():break
                time.sleep(1)
            else:raise TimeoutError(arm)
            if (RUN/('skip-'+arm)).is_file():continue
        importlib.invalidate_caches()
        fn=importlib.import_module('.predict',package=__package__)
        extra,weights=fn.head(arm)
        ckpt={**base,**weights}
        code=fn.seal(arm)
        driver.calls=0
        torch.cuda.reset_peak_memory_stats()
        for k in order:fn.predict(engine,driver,rows[k],net,code,ckpt,arm,extra)
        assert code==fn.seal(arm)
        save(RUN/(arm+'-complete.json'),dict(arm=arm,keys=order,code=code,peak_bytes=torch.cuda.max_memory_allocated(),tuning=ckpt))
        print('completed',arm,stamp()-t)

if __name__=='__main__':main()
