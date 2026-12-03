from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import depth_bev_network as net
torch.manual_seed(620)
torch.set_num_threads(1)
g = net.Grid(0.,-5.,1.,10,10,-2.,2.)
front = torch.tensor([[0.,0.,1.,0.],[-1.,0.,0.,0.],[0.,-1.,0.,0.],[0.,0.,0.,1.]])
proj = net.SpatialProjection(1,g)
k=torch.tensor([[16.,0.,23.5],[0.,16.,7.5],[0.,0.,1.]]).reshape(1,1,3,3)
data=torch.tensor([[[[[1.,2.,4.]]]]])
logits=torch.full((1,1,33,1,3),-torch.inf)
logits[:,:,0]=0.
ok=torch.ones((1,1),dtype=torch.bool)
r=proj(data,logits,k,front[None,None],ok)
observed = {(int(y),int(x)):round(float(r[0,0,y,x]),3) for y,x in torch.nonzero(r[0,1])}
assert observed=={(3,2):4., (3,5):2., (3,8):1.}, observed
print('Left, principal, right image patches => features at row & col:',observed)
for mod in ('forward','left','height','far','invalid'):
    p=front.clone()
    scores=logits.clone()
    good=ok.clone()
    kk=k.clone()
    if mod=='forward': p[0,3]=7
    if mod=='left': p[1,3]=20
    if mod=='height': p[2,3]=2.2
    if mod=='far': scores[:,:,0]=-torch.inf; scores[:,:,-1]=0.
    if mod=='invalid': p.fill_(float('nan')); kk.zero_(); good.fill_(False)
    obs=proj(data,scores,kk,p[None,None],good)
    assert torch.equal(obs,torch.zeros_like(obs)),mod
print('Range, height, invalid K/pose, no-depth tests passed.')
netg=net.Grid(-4.,-8.,1.,24,16,-3.,4.)
model=net.DepthBEVNetwork(netg,16).eval()
B,T,V,H,W=2,4,3,64,96
frames=torch.rand(B,T,V,3,H,W)
intr=torch.tensor([[88.,0.,47.5],[0.,88.,31.5],[0.,0.,1.]]).repeat(B,T,V,1,1)
poses=front.repeat(B,T,V,1,1)
poses[...,2,3]=1.5
motion=torch.eye(3).repeat(B,T,1,1); motion[:,1:,0,2]=.5
route=torch.rand(B,T,5)
valid=torch.ones(B,T,V,dtype=torch.bool); valid[:,:,1]=False
with torch.no_grad():
    base=model(frames,intr,poses,motion,route,valid)
    v2=frames.clone(); i2=intr.clone(); p2=poses.clone()
    v2[:,:,1]=torch.nan; i2[:,:,1]=0; p2[:,:,1]=torch.nan
    poisoned=model(v2,i2,p2,motion,route,valid)
    for key in base: torch.testing.assert_close(base[key],poisoned[key],atol=0,rtol=0)
    v2[:,2:]=torch.rand_like(v2[:,2:])
    cut=model(v2,i2,p2,motion,route,valid)
    for key in base: torch.testing.assert_close(base[key][:,:2],cut[key][:,:2],atol=0,rtol=0)
    prefix=model(frames[:,:2],intr[:,:2],poses[:,:2],motion[:,:2],route[:,:2],valid[:,:2])
    for key in base: torch.testing.assert_close(base[key][:,:2],prefix[key],atol=1e-5,rtol=1e-5)
print('Mask with NaN RGB, singular K, NaN pose exact; no causal prefix change.')
pred=model(frames,intr,poses,motion,route,valid)
for i,key in enumerate(['paths_m','display_logits']):
    model.zero_grad(set_to_none=True)
    pred[key][:,-1].square().mean().backward(retain_graph=i==0)
    grads={name: float(module.weight.grad.norm()) for name,module in [('encoder',model.image_encoder[0]),('depth',model.depth),('appearance',model.appearance),('temporal',model.temporal.gates)]}
    assert all(0<v<float('inf') for v in grads.values()),grads
    print('Grad norms from',key,grads)
ref=torch.full((1,1,1,32,48),float('nan'))
ref[:,:,:,:16,:16]=3.;ref[:,:,:,16:,-16:]=11.
ref[:,:,:,:16,16:32]=2.2;ref[:,:,:,:1,16:32]=63.
testlog=torch.zeros((1,1,1,33,2,3),requires_grad=True)
loss,used=net.reference_depth_loss(testlog,ref)
assert used==2,used
loss.backward()
assert testlog.grad[0,0,0,0,0,0]<0 and testlog.grad[0,0,0,4,1,2]<0
assert torch.equal(testlog.grad[0,0,0,:,0,1],torch.zeros(33))
print('Mixed patch omitted; 3m/11m class labels match spatial positions.')
import math
g2=net.Grid(-5.5,-5.5,1.,11,11,-3.,3.)
# Static pole initially=(3,0). If the car turns 90° to the left,
# it is now straight to its right, at current (0,-3).
prev=torch.zeros(1,1,11,11); prev[0,0,8,5]=1.
tf=torch.tensor([[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]])
now=net.warp_previous(prev,tf,g2)
assert float(now[0,0,5,2])>.99999 and float(now.sum())<1.00001
print('90 degree left turn: stationary pole (3,0) -> (0,-3) in current vehicle frame.')
