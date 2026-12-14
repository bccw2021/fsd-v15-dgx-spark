"""Initialize the frozen networks before the requested module begins work."""
import importlib
import sys
from pathlib import Path
import torch
from V3.common import save,stamp,digest,read
from V3.flash import Renderer
from .paths import OLD,RUN

@torch.no_grad()
def main():
    name=sys.argv[1]
    torch.manual_seed(17)
    t=stamp()
    engine=Renderer()
    identity=read(OLD/'model.json')['engine']
    assert engine.identity==identity
    save(RUN/(name+'-init.json'),dict(model=engine.identity,seconds=stamp()-t,device=torch.cuda.get_device_name(),
         torch=str(torch.__version__),cuda=torch.version.cuda))
    print('model ready',name,stamp()-t,flush=True)
    importlib.import_module('.'+name,package=__package__).run(engine,sys.argv[2:])
if __name__=='__main__':
    main()
