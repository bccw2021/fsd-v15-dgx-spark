"""Offline module only. No teacher pixels are available in this inference path."""
from .experiment import OUT, Engine, read, sha, guard, torch, np, digest
from .align import align_view, Calibrated


def history(key):
    meta=read(OUT/'inputs/manifest.json')
    row=next(r for r in meta['rows'] if r['key']==key)
    file=OUT/'inputs'/f'{key}.npz'
    assert sha(file)==row['input_sha256']
    with np.load(file) as z:
        assert set(z.files)=={'rgb','times','speeds','ids','K'}
        return dict(z)


class AdaptEngine(Engine):
    aligned=True
    @torch.no_grad()
    def condition(self,obs,poses,e,f,d):
        c,stats=super().condition(obs,poses,e,f,d)
        stats.update(guard(c,True))
        if self.aligned:
            feat,weight=align_view(f[-1:],poses,obs['K'])
            c[:,:,720:1104]=feat
            c[:,:,1104:1105]=weight
            assert not c[:,:,720:1104].masked_select((weight==0).expand_as(feat)).any()
            assert digest(c[:,:,:720])==stats['rays']
            assert torch.equal(c[0,0,720:1104],f[-1])
            stats.update(alignment='rotation only',mean_support=float(weight[:,1:].mean()),
                         final_support=float(weight[:,-1].mean()))
        return c,stats
    def install(self):
        pose=Calibrated(self.model.net.pose_encoder).cuda()
        self.model.net.pose_encoder=pose
        return pose
