"""Small conditional pixel diffusion; separate from NavDP trajectory diffusion.

DDPM forward noising: 1,000 cosine steps, x0 prediction. DDIM inference: 20
deterministic updates by default, with a private generator for initial noise.
There is no RGB target encoder or image-copy input in the learned branch.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU(),
                               nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU())
        self.skip=nn.Conv2d(a,b,1) if a!=b else nn.Identity()
    def forward(self,x):
        return self.net(x)+self.skip(x)


class GridVisualGenerator(nn.Module):
    def __init__(self,kind='diffusion',width=24,grid=8):
        super().__init__()
        if kind not in ['diffusion','regression']:
            raise ValueError(kind)
        self.kind=kind;self.width=width;self.grid=grid
        if grid not in [8,14]:raise ValueError(grid)
        self.uv_adapter=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,width))
        self.condition=nn.Sequential(nn.Linear(48,width*2),nn.SiLU(),nn.Linear(width*2,width))
        self.entry=Block(width+9,width)
        self.down1=Block(width,width*2)
        self.down2=Block(width*2,width*3)
        self.up1=Block(width*5,width*2)
        self.up2=Block(width*3,width)
        self.output=nn.Conv2d(width,3,1)
        from diffusers import DDPMScheduler,DDIMScheduler
        self.training_scheduler=DDPMScheduler(num_train_timesteps=1000,beta_schedule='squaredcos_cap_v2',prediction_type='sample')
        self.inference_scheduler=DDIMScheduler.from_config(self.training_scheduler.config)

    def forward(self,noisy,t,features,geometry,view,previous=None,previous_mask=None):
        b,_,h,w=noisy.shape
        if features.shape[1:]!=(self.grid*self.grid,384):
            raise ValueError('Unexpected grid token shape')
        if previous is None:previous=torch.zeros_like(noisy)
        if previous_mask is None:previous_mask=noisy.new_zeros(b,1,h,w)
        features=torch.nan_to_num(features)
        spatial=self.uv_adapter(features).transpose(1,2).reshape(b,self.width,self.grid,self.grid)
        spatial=F.interpolate(spatial,size=(h,w),mode='bilinear',align_corners=False)
        frequencies=torch.exp(torch.arange(16,device=noisy.device)*(-math.log(10000)/15))
        phase=t.float().reshape(-1,1)*frequencies
        condition=self.condition(torch.cat([phase.sin(),phase.cos(),view],1))[:,:,None,None]
        previous=torch.where(previous_mask.bool(),previous,torch.zeros_like(previous))
        a=self.entry(torch.cat([noisy,spatial+condition,geometry,previous,previous_mask],1))
        b=self.down1(F.avg_pool2d(a,2));c=self.down2(F.avg_pool2d(b,2))
        d=self.up1(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='nearest'),b],1))
        e=self.up2(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='nearest'),a],1))
        return self.output(e).tanh()

    def loss(self,batch,generator,previous=None,previous_mask=None):
        target=batch['target']
        if self.kind=='regression':
            t=torch.zeros(len(target),device=target.device,dtype=torch.long);noisy=torch.zeros_like(target)
        else:
            t=torch.randint(0,1000,(len(target),),device=target.device,generator=generator)
            noise=torch.randn(target.shape,device=target.device,generator=generator)
            noisy=self.training_scheduler.add_noise(target,noise,t)
        predicted=self(noisy,t,batch['features'],batch['geometry'],batch['view'],previous,previous_mask)
        return F.mse_loss(predicted.float(),target.float())

    @torch.no_grad()
    def sample(self,features,geometry,view,generator,steps=20,previous=None,previous_mask=None):
        b,_,h,w=geometry.shape
        if self.kind=='regression':
            return self(geometry.new_zeros(b,3,h,w),torch.zeros(b,device=geometry.device),features,geometry,view,previous,previous_mask)
        x=torch.randn((b,3,h,w),device=geometry.device,generator=generator)
        self.inference_scheduler.set_timesteps(steps,device=x.device)
        for t in self.inference_scheduler.timesteps:
            clean=self(x,t.expand(b),features,geometry,view,previous,previous_mask)
            x=self.inference_scheduler.step(clean,t,x,eta=0).prev_sample
        return x.clamp(-1,1)
