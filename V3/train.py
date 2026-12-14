"""Fit just the shared-feature -> Wan 2.1 source correction using real paired road clips."""
import platform
import torch, numpy as np
from scripts.depthpro2_streaming_uve import StreamingDepthPro2UVE
from .common import V,ROOT,RUN,sha,stamp,read,save,digest,check_vendor
from .codec import codec,encode,decode
from .bridge import source,design,refine

BASE=ROOT/'runs/v2-camera-landmarks-20261213/shots'
WIDE=ROOT/'runs/v2-camera-wide-20261213/wide'
C=RUN/'causal'
REGULARIZER=4096.

def splits():
    shots=read(BASE/'index.json')
    rows=read(WIDE/'index.json')
    sets={}
    for group in ['train','dev','replay','heldout']:
        sel=[a for a in rows if a['split']==group]
        sets[group]={k:sorted({a[k] for a in sel}) for k in ('route','day','video_sha256')}
        for b in sets:
            if b==group:continue
            for k in ('route','day','video_sha256'):
                if set(sets[b][k])&set(sets[group][k]):raise ValueError('split overlap')
    if [sum(r['split']==g for r in shots) for g in ('train','dev')]!=[64,16]:raise ValueError('unexpected splits')
    return shots,{r['key']:r for r in rows},sets

def fixed_heading_labels(target,rotation,K):
    """Scoring/supervision only. R maps a recorded future camera into the cutoff frame."""
    device=target.device
    k=torch.as_tensor(K,dtype=torch.float32,device=device)
    r=torch.as_tensor(rotation,dtype=torch.float32,device=device)
    y,x=torch.meshgrid(torch.arange(256,device=device),torch.arange(448,device=device),indexing='ij')
    pixels=torch.stack([x,y,torch.ones_like(x)],-1).float()
    q=torch.einsum('nij,hwj->nhwi',k@r[1:].transpose(1,2)@torch.linalg.inv(k),pixels)
    uv=q[...,:2]/q[...,2:].clamp_min(.01)
    grid=(uv+.5)/q.new_tensor([224,128])-1
    mask=((uv>=0)&(uv<=q.new_tensor([447,255]))).all(-1)&(q[...,2]>0)
    aligned=torch.nn.functional.grid_sample(target[1:],grid,align_corners=False,padding_mode='border')
    valid=torch.nn.functional.avg_pool2d(mask[:,None].float(),8).reshape(2,4,32,56).amin(1)==1
    return torch.cat([target[:1],aligned]),mask,valid


def case(uve,vae,spec,row):
    key=spec['key']
    p=BASE/(key+'.npz');q=WIDE/(key+'.npz')
    assert sha(p)==spec['sha256']==row['packet_sha256'] and sha(q)==row['sha256']
    assert spec['route']==row['route'] and spec['split']==row['split']
    with np.load(p) as data,np.load(q) as width:
        K=data['K'];obs=data['history'];wide=width['rgb'];times=data['times']
        assert np.array_equal(wide[:,:,192:640],obs)
        assert all(np.array_equal(data[k],width[k]) for k in ('K','times','ids'))
        assert np.array_equal(data['target_ids'],data['ids'][-1]+np.arange(0,17,2))
        assert np.max(np.abs(np.diff(data['target_times'])-.1))<.01
        assert data['target_times'][0]==times[-1]
        can=read(RUN/'can.json')[key]
        assert can['folder']==spec['folder'] and can['cutoff']==times[-1] and 0<=times[-1]-can['time']<=.1
        request=np.repeat(np.eye(4)[None],9,axis=0)
        request[:,2,3]=can['speed_mps']*np.arange(9)*.1
        uve.reset(key)
        for frame,t in zip(obs,times,strict=True):
            result=uve.step(frame,float(t),key,float(K[0,0]))
        z,g,c,v=source(vae,wide[-1],result['depth_m'],K,request)
        f=result['features'][None]
        x=design(f,z,g,c,v)
        # Future images first opened below. They never enter design() or source().
        truth=data['target']
        assert np.array_equal(truth[0],obs[-1])
        tgt=torch.tensor(truth,device='cuda').permute(0,3,1,2).float()/127.5-1
        aligned,mask,valid=fixed_heading_labels(tgt,data['poses'][:,:3,:3],K)
    labels=encode(vae,aligned)
    truth=((aligned.permute(0,2,3,1)+1)*127.5).round().byte().cpu().numpy()
    assert torch.equal(labels[:,:,:1],z[:,:,:1])
    return x,z,labels,truth,valid,mask.cpu().numpy(),dict(speed_mps=can["speed_mps"],cells=int(valid.sum()),coverage=float(mask.float().mean()),key=key,split=spec['split'],route=spec['route'],packet=spec['sha256'],wide=row['sha256'],
         feature=digest(f),depth=digest(result['depth_m']),source=digest(z),labels=digest(labels),mean_confidence=float(c.mean()))

@torch.no_grad()
def main():
    t=stamp()
    torch.manual_seed(17)
    shots,wide,sets=splits()
    assert not (C/'adapter.pt').exists()
    C.mkdir(exist_ok=True,parents=True)
    uve=StreamingDepthPro2UVE()
    vae=codec()
    cfg=dict(contract='V3-UVE-Wan21-417x16-causal',regularizer=REGULARIZER,bound=.45,seed=17,cutoff_frames=4,commit=check_vendor(),
             device=torch.cuda.get_device_name(),torch=str(torch.__version__),python=platform.python_version(),cuda=torch.version.cuda,
             files={str(p.relative_to(ROOT)):sha(p) for p in [V/'train.py',V/'can.py',RUN/'can.json',V/'PLAN.md',V/'bridge.py',V/'codec.py',V/'weights.json',
                ROOT/'scripts/depthpro2_streaming_uve.py',BASE/'index.json',WIDE/'index.json']},uve=uve.signature())
    save(C/'config.json',cfg);save(C/'splits.json',sets)
    gram=torch.zeros(417,417,dtype=torch.float64,device='cpu')
    rhs=torch.zeros(417,16,dtype=torch.float64,device='cpu')
    rows=[];dev=[]
    for spec in sorted(shots,key=lambda r:(r['split']!='train',r['key'])):
        x,z,y,gt,valid,mask,r=case(uve,vae,spec,wide[spec['key']])
        if spec['split']=='train':
            X=x[valid].float()
            Y=(y[0,:,1:].float()-z[0,:,1:].float()).permute(1,2,3,0)[valid]
            gram+=(X.T@X).cpu().double()
            rhs+=(X.T@Y).cpu().double()
        else:dev.append((x,z,y,gt,valid,mask,r))
        rows.append(r)
        if len(rows)%8==0 or len(rows)==1:print('encoded',len(rows),r['key'],round(stamp()-t,2))
    assert len(rows)-len(dev)==64 and len(dev)==16
    weight=torch.linalg.solve(gram+torch.eye(417,dtype=gram.dtype)*REGULARIZER,rhs).float()
    assert torch.isfinite(weight).all() and weight[:384].norm()>0
    torch.save(dict(config=cfg,weight=weight,gram=gram,rhs=rhs,train=[r['key'] for r in rows if r['split']=='train']),C/'adapter.pt')
    weight=weight.cuda()
    for x,z,y,gt,valid,mask,r in dev:
        no=x.clone();no[...,:384]=0
        for label,code in [('geometry',z),('masked',refine(z,no,weight)),('uve',refine(z,x,weight))]:
            rgb=decode(vae,code)
            r[label]=dict(mse=float((code[:,:,1:].float()-y[:,:,1:].float()).square()[0,:,valid].mean()),mae=float(np.abs(rgb[1:].astype(float)-gt[1:])[mask].mean()))
    vals={a:{m:float(np.mean([r[a][m] for *_,r in dev])) for m in ('mse','mae')} for a in ('geometry','masked','uve')}
    result=dict(train_windows=64,train_cells=sum(r['cells'] for r in rows if r['split']=='train'),dev_windows=16,weight_sha256=sha(C/'adapter.pt'),
                dev_window_mean=vals,wall_s=stamp()-t,rows=rows)
    save(C/'summary.json',result)
    print('dev',vals,'elapsed',result['wall_s'])
if __name__=='__main__':main()
