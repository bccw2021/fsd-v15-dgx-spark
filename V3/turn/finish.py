"""Verify locally produced epoch files, score development pairs, then run both frozen replays."""
import torch
from V3.common import read,save,stamp,sha
from V3.flash import Renderer
from V3.drive import Drive
from .paths import RUN,PRIOR

def main():
    from . import train,predict,extra,portable
    t=stamp()
    torch.manual_seed(17)
    engine=Renderer()
    driver=Drive()
    assert engine.identity==read(PRIOR/'predict-init.json')['model']
    save(RUN/'resume-init.json',dict(seconds=stamp()-t,checkpoint=sha(train.WEIGHT),device=torch.cuda.get_device_name()))
    print('ready for evaluation',stamp()-t)
    if (RUN/"fit"/"before.json").exists() and not (RUN/"fit"/"after.json").exists():print("rechecking development from step 64")
    portable.convert()
    with portable.local_scalars():
        train.run(engine,driver,'train')
        print('development done',stamp()-t)
        torch.cuda.empty_cache()
        predict.run(engine,driver,'tuned')
        print('tuned done',stamp()-t)
        torch.cuda.empty_cache()
        extra.run(engine,driver)
        print('sensor done',stamp()-t)
if __name__=='__main__': main()
