"""Road-specific NavDP diffusion over frozen, verified Depth Pro 2 tokens.

Uses past CAN speed and nominal .5..4s horizons; no future observation enters
conditioning. No measured depth is available in this single-front-view branch.
"""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from scripts.navdp_intern_model import NavDPIntern
from scripts.train_comma_pilot import Windows


class RoadWindows(Windows):
    def __init__(self, manifest, root, split):
        super().__init__(manifest, root, split)
        routes = sorted({w['route'] for w in self.windows})
        self.records = [{'scene':r} for r in routes]
        lookup = {r:i for i,r in enumerate(routes)}
        self.items = [(lookup[w['route']], i) for i,w in enumerate(self.windows)]

    def __getitem__(self, i):
        features, speed, dt, target, cv, _ = super().__getitem__(i)
        nominal = torch.arange(1,9)*.5
        base = torch.stack((speed[-1]*nominal, torch.zeros(8)), -1)
        residual = target-base
        actions = torch.diff(torch.cat((torch.zeros(1,2), residual)), dim=0)*.04
        if actions.abs().max() > 1.2:
            raise ValueError('Road residual outside declared 30m/step support; do not silently clip labels')
        return {'rgb':features.reshape(4,384,8).transpose(1,2), 'speed':speed, 'history_dt':dt,
                'history_valid':torch.ones(4,dtype=torch.bool), 'target':target, 'actions':actions,
                'base':base, 'cv':cv, 'token':self.windows[i]['token'], 'scene':self.windows[i]['route']}


class RoadNavDP(NavDPIntern):
    def __init__(self, decoder_layers=8):
        super().__init__(memory=4, horizon=8, decoder_layers=decoder_layers)
        del self.depth_encoder
        self.visual_pos = nn.Parameter(torch.randn(1,32,384)*.02)
        self.rgb_adapter = nn.Sequential(nn.LayerNorm(384), nn.Linear(384,384))
        self.past_vehicle = nn.Linear(2,384)
        self.action_embed = nn.Linear(2,384)
        self.noise_head = nn.Linear(384,2)
        self.config.update(rgb_tokens=8, depth='unavailable, branch removed', action_channels=2,
                           normalization='residual xy increment * 0.04; nominal past-CAN base')

    def road_context(self, batch):
        rgb = self.rgb_adapter(batch['rgb'])
        past = torch.stack((batch['speed']/40, batch['history_dt']/2), -1)
        tokens = (rgb + self.past_vehicle(past)[:,:,None]).flatten(1,2) + self.visual_pos
        return self.project(self.fusion(self.queries.expand(len(rgb),-1,-1), tokens))

    def training_loss(self, batch):
        context = self.road_context(batch)
        actions = batch['actions']; b = len(actions)
        time = torch.randint(0,10,(b,),device=actions.device)
        noise = torch.randn_like(actions)
        noisy = self.scheduler.add_noise(actions, noise, time)
        prediction = self.predict_noise(noisy, time, context)
        noise_loss = F.mse_loss(prediction.float(), noise)
        alpha = self.scheduler.alphas_cumprod.to(actions.device)[time][:,None,None]
        estimated = ((noisy-(1-alpha).sqrt()*prediction.detach().float())/alpha.sqrt()).clamp(-1.2,1.2)
        perturbed = (actions + torch.randn_like(actions)*.04).clamp(-1.2,1.2)
        candidates = torch.stack((actions, perturbed, estimated),1).detach()
        paths = candidates.cumsum(2)/.04 + batch['base'][:,None]
        # Ten-metre scale prevents exp() saturation on road horizons.
        targets = torch.exp(-(paths-batch['target'][:,None]).norm(dim=-1).mean(-1)/10)
        scores = self.score(candidates.flatten(0,1), context.repeat_interleave(3,0)).reshape(b,3)
        score_loss = F.mse_loss(scores.float(), targets)
        return .8*noise_loss+.2*score_loss, {'noise_mse':noise_loss.detach(), 'matching_score_mse':score_loss.detach()}

    @torch.no_grad()
    def sample(self, batch, generator, candidates=3):
        context = self.road_context(batch).repeat_interleave(candidates,0)
        actions = torch.randn(len(context),8,2,device=context.device,generator=generator)
        self.scheduler.set_timesteps(10, device=context.device)
        for t in self.scheduler.timesteps:
            prediction = self.predict_noise(actions,t.expand(len(context)),context)
            actions = self.scheduler.step(prediction.float(),t,actions,generator=generator).prev_sample
        scores = self.score(actions,context).reshape(-1,candidates)
        paths = actions.cumsum(1).reshape(-1,candidates,8,2)/.04 + batch['base'][:,None]
        return paths,scores
