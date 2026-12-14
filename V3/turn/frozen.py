"""Public inference API. Requires only the weights-only portable adapter, no training logs or labels."""
import torch
from V3 import flash
from V3.common import sha,digest
from V3.codec import decode
from V3.revision.fast import sample
from .adapter import CONTRACT,install,bind
from .paths import RUN
from .source import build

PORTABLE=RUN/'fit/portable.pt'
EXPECTED='032a1244cfc4c6887e5ee2ea4a28bbc73ccf0606f299ea388af695e11c9139cb'


def read_weights():
    if sha(PORTABLE)!=EXPECTED:raise ValueError('checkpoint checksum')
    saved=torch.load(PORTABLE,weights_only=True,map_location='cpu')
    if (saved['config']['contract']!=CONTRACT or saved['config']['checkpoint']!=flash.WEIGHTS or
        saved['step']!=64 or saved['epoch']!=1):
        raise ValueError('wrong V3 adapter stage')
    return saved['model']


class Turn:
    """One single-threaded instance. No live camera access. Use the offline replay keys or aliases."""
    def __init__(self,engine,driver):
        self.engine,self.driver=engine,driver
        model=install(engine.dit)
        model.load_state_dict(read_weights(),strict=True)
        model.eval().requires_grad_(False)
        if any(p.requires_grad for p in engine.dit.parameters()):raise RuntimeError('unfrozen model')

    @torch.no_grad()
    def __call__(self,source):
        shot=self.driver.predict(source,seed=17)
        z,info,draft,masks,_=build(self.engine,self.driver,shot,'tuned')
        controls=flash.camera_inputs(shot.K,shot.poses_m,shot.poses_m)
        bind(self.engine.dit,masks)
        frame=torch.as_tensor(shot.rgb,device='cuda').permute(2,0,1)[None].float()/127.5-1
        clip=self.engine.image.encode_image([frame])
        noise=torch.randn(flash.SHAPE,generator=torch.Generator('cpu').manual_seed(17)).to('cuda',torch.bfloat16)
        out,_=sample(self.engine,noise,z,clip,controls,4)
        return decode(self.engine.vae,out),shot.driver,info


if __name__=='__main__':
    from .adapter import RegionRank
    m=RegionRank()
    m.load_state_dict(read_weights(),strict=True)
    print('portable adapter loaded',sum(p.numel() for p in m.parameters()),digest(m.up.weight))
