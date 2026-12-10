"""Readout-scope diagnosis. Rotation is used only after inference for scoring."""
from .runtime import *
from .schedule import ARMS
import torch.nn.functional as F

def overlap(rgb,poses,K,image):
    # A direction visible in the *same instant* source. Never touch a generated pixel.
    H,W=image.shape[:2]
    y,x=np.indices((H,W),dtype=float)
    xyz=np.stack([x,y,np.ones_like(x)],axis=-1)@np.linalg.inv(K).T
    x0=torch.from_numpy(image).permute(2,0,1).float()[None]
    rows=[]
    for i in range(1,len(rgb)):
        uv=xyz@poses[i,:3,:3].T@K.T
        ok=uv[:,:,2]>0
        u,v=(uv[:,:,:2]/uv[:,:,2:]).transpose(2,0,1)
        ok&=(u>=0)&(u<W-1)&(v>=0)&(v<H-1)
        g=torch.from_numpy(np.stack([(2*u+1)/W-1,(2*v+1)/H-1],-1)).float()
        ref=F.grid_sample(x0,g[None],align_corners=False)[0].permute(1,2,0).numpy()
        rows.append(dict(frame=i,coverage=ok.mean().item(),mae=float(np.abs(ref-rgb[i])[ok].mean())))
    return rows
@torch.no_grad()
def main():
    engine=Engine();dest=RUN/'probe';dest.mkdir(exist_ok=True)
    res={}
    for src,trajectory in [('day','pan_left'),('night','pan_right')]:
        obs=observations(src);p=path(trajectory,61)
        start,e,f,d=engine.encode(obs)
        c,info=engine.condition(obs,p,e,f,d)
        n=initial_noise(17,16,'cuda')
        res[src]={}
        for name in ('full','outside','no_reader','road'):
            cond=c[:,:3].clone()
            if name=='outside':cond[:,:,-64:]*=(1.-cond[:,:,1105:1106])
            if name=='no_reader':cond[:,:,-64:]=0.
            if name=='road':cond=cond[:,:,:1105]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                latent,_=sample(engine.model,start,cond,n[:,:,:3],ARMS['cache'])
                rgb=engine.decode(latent,None)
            rows=overlap(rgb,p,obs['K'],obs['rgb'][-1])
            np.save(dest/f'{src}-{name}.npy',rgb)
            res[src][name]=dict(mae=sum(r['mae'] for r in rows)/8,rows=rows,rgb=digest(rgb))
            print(src,name,res[src][name]['mae'],flush=True)
    save(dest/'summary.json',res)
if __name__=='__main__':main()
