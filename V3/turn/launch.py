"""Load once, run stages in a fixed order. A file barrier lets the host complete preflight checks."""
import sys,time,importlib,platform
from pathlib import Path
import torch
from V3.common import stamp,sha,save,read
from V3.flash import Renderer
from V3.drive import Drive
from .paths import RUN,PRIOR

def main():
    args=sys.argv[1:]
    gate='--gate' in args
    tasks=[x for x in args if x!='--gate']
    assert tasks and set(tasks)<=set(('mask','search','train','tuned'))
    t=stamp()
    torch.manual_seed(17)
    engine=Renderer()
    assert engine.identity==read(PRIOR/'predict-init.json')['model']
    driver=Drive()
    info=dict(model=engine.identity, init_s=stamp()-t, torch=str(torch.__version__),cuda=torch.version.cuda,
              python=platform.python_version(),device=torch.cuda.get_device_name(),args=args)
    save(RUN/('init-'+str(time.time_ns())+'.json'),info)
    print('ready', info['init_s'])
    for stage in tasks:
        if gate:
            for _ in range(1800):
                if (RUN/('ready-'+stage)).is_file(): break
                time.sleep(1)
            else: raise TimeoutError(stage)
        print('start',stage,flush=True)
        fn=importlib.import_module('.train' if stage=='train' else '.predict',package=__package__)
        fn.run(engine,driver,stage)
        torch.cuda.empty_cache()
        print('finished',stage,stamp()-t,flush=True)

if __name__=='__main__':main()
