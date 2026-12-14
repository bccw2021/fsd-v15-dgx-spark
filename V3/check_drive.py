"""Compare live GPU features and driving outputs to the sealed V2 traces before rendering."""
import torch
from .common import *
from .drive import Drive
from .codec import codec,encode,decode
@torch.no_grad()
def check():
    print('source',check_vendor())
    engine=Drive()
    vae=codec()
    rows=[]
    for key in ['tr2','ts1','curve-04','curve-01']:
        a=engine.predict(key)
        prior=read(ROOT/f'runs/v2-camera-i-20261213/final/cases/{key}/driver.json')
        same={k:a.driver[k]==prior[k] for k in ['scores','trajectories','selected','camera','heading','joint']}
        same['feature']=digest(a.feature)==prior['shared']['sha256']
        print(key,same)
        assert all(same.values())
        src=(torch.tensor(a.rgb,device='cuda').permute(2,0,1).float()/127.5-1)[None].expand(9,-1,-1,-1)
        start=stamp();z=encode(vae,src);mid=stamp()
        rgb=decode(vae,z);end=stamp()
        rows.append(dict(key=key,same=same,shape=list(a.feature.shape),latent=list(z.shape),encoder_s=mid-start,
                         decoder_s=end-mid,reconstruction_mae=float(np.abs(a.rgb.astype(float)-rgb[0]).mean())))
        print(rows[-1])
    save(RUN/'drive_check.json',rows)
if __name__=='__main__':check()
