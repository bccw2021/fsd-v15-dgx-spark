"""Supervision strictly after generation. No detector, destination pixels or measured yaw at inference."""
import torch
from torch.nn import functional as F
from V3.turn.adapter import side_rays

def sample_grid(yaw,k,h=256,w=448):
    # Target -> previous camera, rotation only. Positive horizontal yaw is a right turn.
    y,x=torch.meshgrid(torch.arange(h,device=k.device),torch.arange(w,device=k.device),indexing='ij')
    dx=(x-k[0,2])/k[0,0]
    dy=(y-k[1,2])/k[1,1]
    step=torch.diff(torch.cat([yaw.new_zeros(1),yaw]))[:,None,None]
    a,b=step.cos(),step.sin()
    z=(a-b*dx).clamp_min(.05)
    u=(dx*a+b)/z*k[0,0]+k[0,2]
    v=dy/z*k[1,1]+k[1,2]
    return (torch.stack((u,v),-1)+.5)/k.new_tensor([w/2,h/2])-1

def weight_mean(error,weight):
    return (error*weight).sum()/weight.sum().clamp_min(1.)

def texture(im):
    return im-F.avg_pool2d(im,5,1,2,count_include_pad=False)

def geometric(video,real,car,k,request,actual):
    """Compare consecutive rotation-compensated residuals, masking moving objects and occlusions."""
    g=sample_grid(request,k)
    gt=sample_grid(actual,k)
    prev=F.grid_sample(video[:-1],g,align_corners=False)
    ref=F.grid_sample(real[:-1],gt,align_corners=False)
    # Supervise the background where the rotation-only assumption is credible in the recorded pair.
    moving=F.max_pool2d(car,9,1,4)
    prev_mask=F.grid_sample(moving[:-1],gt,align_corners=False)
    visible=((g.abs()<.985)&(gt.abs()<.985)).all(-1)[:,None]
    background=visible & (prev_mask<.01)&(moving[1:]<.01)
    agreement=(ref-real[1:]).abs().mean(1,keepdim=True)
    texture_w=(texture(real[1:]).abs().mean(1,keepdim=True)*16).clamp(.05,1)
    reliable=background*(1-agreement/.16).clamp_min(0)*texture_w
    res=(video[1:]-prev)-(real[1:]-ref)
    # Direct consistency and a residual relative to real motion. No label-conditioned generation.
    geom=weight_mean((.7*res.abs()+.3*(video[1:]-prev).abs()).mean(1,keepdim=True),reliable)
    return geom,int((reliable>.025).sum())

def compute(video,real,z,label,masks,controls,vehicle,k,request,actual):
    error=video[1:]-real[1:]
    rgb=error.abs().mean(1,keepdim=True)
    side=side_rays(controls['control_camera_latents_input'])
    outside=masks['outside']
    w=(1+2*side.float()+4*outside.float()+3*masks['void'].float())[:,None]
    main=weight_mean(rgb,w)
    grad=.5*sum(weight_mean(error.diff(dim=d).abs().mean(1,keepdim=True),w.narrow(d,0,w.size(d)-1)) for d in (2,3))
    latent=(z[0,:,1:].float()-label[0,:,1:].float()).abs().mean(0)
    compressed=weight_mean(latent,F.avg_pool2d(w,8).reshape(2,4,32,56).mean(1))
    # Separate normalization prevents a small vehicle from being diluted by the road surface.
    roi=vehicle[1:]*(1+side[:,None].float())
    vehicle_color=weight_mean(rgb,roi)
    vehicle_edge=weight_mean(texture(error).abs().mean(1,keepdim=True),roi)
    geometry,n=geometric(video,real,vehicle,k,request,actual)
    total=main+.5*grad+.15*compressed+.6*geometry+.6*vehicle_color+.9*vehicle_edge
    parts=dict(loss=total,color=main,spatial=grad,latent=compressed,geometry=geometry,vehicle=vehicle_color,
               vehicle_edge=vehicle_edge,mae=rgb.mean()*127.5)
    evidence={name:float(v.detach()) for name,v in parts.items()}
    evidence.update(background_support=n,vehicle_pixels=int(vehicle[1:].sum()))
    return total,evidence
