from unittest.mock import patch
from .shared import D, OLD, read, sha
from .route import retrieve, MissingPose
from V2.atlas_views import runtime as rt
from V2.atlas_views import detail as reader_module
from V2.atlas_factor.adapt import history
from V2.atlas_factor.experiment import guard
import torch
import numpy as np

class MemoryEngine(rt.Engine):
    legacy=False
    def __init__(self):
        super().__init__()
        if self.provenance['weights']!=read(OLD/'training/environment.json')['weights']:
            raise RuntimeError('parent weight drift')
        self.model.net.pose_encoder=MissingPose(self.model.net.pose_encoder).cuda().eval()
    @torch.no_grad()
    def condition(self,obs,poses,e,f,d):
        if self.legacy:
            c,stats=super().condition(obs,poses,e,f,d)
            stats.update(guard(c,True))
            return c,stats
        def lookup(*args,**kwargs):
            mem,self.route,self.maps=retrieve(*args,**kwargs)
            new,good=self.maps['new'],self.maps['supported']
            return mem,dict(source_frames=15,history_only=True,new=int(new.sum()),supported=int(good.sum()),
                            group_missing=float(self.route.sum()),target_frames=60,internal_frames=61,
                            groups=15,geometry='past CAN + estimated depth; two observations per subcell')
        # Keep the original ray path unchanged. Only this isolated process uses the new reader.
        with patch.object(reader_module,'detail_condition',lookup):
            c,stats=super().condition(obs,poses,e,f,d)
        stats['rays']=rt.digest(c[:,:,:720])
        stats['directions_sha']=rt.digest(self.maps['new'])
        stats['route_sha']=rt.digest(self.route)
        return torch.cat([c,self.route],dim=2),stats

    def store_maps(self,key):
        folder=D/'routes'
        folder.mkdir(exist_ok=True)
        file=folder/f'{key}.npz'
        data={k:v.cpu().numpy() for k,v in self.maps.items()}
        data['gate']=self.route[0,1:,0].cpu().numpy()
        if not file.exists():np.savez(file,**data)
        with np.load(file) as z:
            assert all(np.array_equal(z[k],v) for k,v in data.items())
        return sha(file)
