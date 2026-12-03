"""NavDP no-goal diffusion adaptation for InternData-N1 VLN-CE.

References: source/NavDP/baselines/navdp and source/InternNav (MIT).
See docs/NavDP-适配.md for deliberate differences, especially critic labels.
"""
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'source/NavDP/baselines/navdp'))
from depth_anything.depth_anything_v2.dinov2 import DINOv2


def rgb_encoder(weights, device='cuda'):
    model = DINOv2('vits')
    state = torch.load(weights, map_location='cpu', weights_only=True)
    state = {k.removeprefix('pretrained.'): v for k, v in state.items() if k.startswith('pretrained.')}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def encode_rgb(model, rgb, grid=8):
    x = rgb.permute(0, 3, 1, 2).float()/255.
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    tokens = model.get_intermediate_layers((x-mean)/std)[0]
    spatial = tokens.transpose(1, 2).reshape(len(x), 384, 16, 16)
    return F.adaptive_avg_pool2d(spatial, (grid, grid)).flatten(2).transpose(1, 2)


class NavDPIntern(nn.Module):
    def __init__(self, memory=8, horizon=24, token_dim=384, decoder_layers=8, rgb_grid=8):
        super().__init__()
        from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
        if token_dim != 384:
            raise ValueError('Depth ViT-S token dimension is 384')
        self.config = dict(memory=memory, horizon=horizon, token_dim=token_dim,
                           decoder_layers=decoder_layers, rgb_grid=rgb_grid)
        self.memory, self.horizon = memory, horizon
        self.depth_encoder = DINOv2('vits')
        self.visual_pos = nn.Parameter(torch.randn(1, memory*rgb_grid**2+256, token_dim)*.02)
        self.queries = nn.Parameter(torch.randn(1, memory*16, token_dim)*.02)
        self.fusion = nn.TransformerDecoder(nn.TransformerDecoderLayer(
            token_dim, 8, dim_feedforward=2048, batch_first=True), 2)
        self.project = nn.Linear(token_dim, token_dim)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(
            token_dim, 8, dim_feedforward=4*token_dim, activation='gelu',
            batch_first=True, norm_first=True), decoder_layers)
        self.action_embed = nn.Linear(3, token_dim)
        self.cond_pos = nn.Parameter(torch.randn(1, memory*16+4, token_dim)*.02)
        self.action_pos = nn.Parameter(torch.randn(1, horizon, token_dim)*.02)
        self.norm = nn.LayerNorm(token_dim)
        self.noise_head = nn.Linear(token_dim, 3)
        self.critic_head = nn.Linear(token_dim, 1)
        self.register_buffer('time_freq', torch.exp(torch.arange(token_dim//2)*(-math.log(10000)/(token_dim//2-1))))
        self.register_buffer('causal_mask', torch.triu(torch.ones(horizon, horizon, dtype=torch.bool), 1))
        critic_mask = torch.zeros(horizon, memory*16+4, dtype=torch.bool)
        critic_mask[:, :4] = True
        self.register_buffer('critic_mask', critic_mask)
        self.scheduler = DDPMScheduler(num_train_timesteps=10, beta_schedule='squaredcos_cap_v2',
            clip_sample=True, clip_sample_range=1.2, prediction_type='epsilon')

    def context(self, rgb, depth, history_valid):
        # Only the externally cached, pretrained RGB encoder is frozen.
        # Depth ViT, query fusion and projection must retain their gradients.
        depth_tokens = self.depth_encoder.get_intermediate_layers(depth.expand(-1, 3, -1, -1))[0]
        b, t, p, d = rgb.shape
        tokens = torch.cat((rgb.reshape(b, t*p, d), depth_tokens), 1) + self.visual_pos
        mask = torch.cat((~history_valid.repeat_interleave(p, 1),
                          torch.zeros(b, 256, device=rgb.device, dtype=torch.bool)), 1)
        return self.project(self.fusion(self.queries.expand(b, -1, -1), tokens, memory_key_padding_mask=mask))

    def conditioning(self, context, timesteps=None):
        b = len(context)
        goals = context.new_zeros(b, 3, context.shape[-1])  # explicitly unknown navigation
        if timesteps is None:
            time = goals[:, :1]
        else:
            time = timesteps[:, None].float() * self.time_freq[None]
            time = torch.cat((time.sin(), time.cos()), -1).to(context.dtype)[:, None]
        return torch.cat((time, goals, context), 1) + self.cond_pos

    def predict_noise(self, actions, timesteps, context):
        output = self.decoder(self.action_embed(actions)+self.action_pos,
                              self.conditioning(context, timesteps), tgt_mask=self.causal_mask)
        return self.noise_head(self.norm(output))

    def score(self, actions, context):
        output = self.decoder(self.action_embed(actions)+self.action_pos,
                              self.conditioning(context), memory_mask=self.critic_mask)
        return self.critic_head(self.norm(output).mean(1)).squeeze(-1)

    def training_loss(self, batch):
        context = self.context(batch['rgb'], batch['depth'], batch['history_valid'])
        actions = batch['actions']
        b = len(actions)
        timestep = torch.randint(0, 10, (b,), device=actions.device)
        noise = torch.randn_like(actions)
        noisy = self.scheduler.add_noise(actions, noise, timestep)
        prediction = self.predict_noise(noisy, timestep, context)
        noise_loss = F.mse_loss(prediction.float(), noise)
        # Augmented demonstrations + current denoiser reconstruction teach a
        # demonstration-matching score. There are no ESDF/safety targets here.
        rotated = actions.clone()
        angle = torch.empty(b, device=actions.device).uniform_(-math.pi/3, math.pi/3)
        cs, sn = angle.cos()[:, None], angle.sin()[:, None]
        rotated[..., 0] = cs*actions[..., 0] - sn*actions[..., 1]
        rotated[..., 1] = sn*actions[..., 0] + cs*actions[..., 1]
        rotated[:, 0, 2] += angle
        alpha = self.scheduler.alphas_cumprod.to(actions.device)[timestep][:, None, None]
        estimated = ((noisy-(1-alpha).sqrt()*prediction.detach().float())/alpha.sqrt()).clamp(-1.2, 1.2)
        candidates = torch.stack((actions, rotated, estimated), 1).detach()
        xy = candidates[..., :2].cumsum(2)/4
        target_score = torch.exp(-(xy-batch['target'][:, None, :, :2]).norm(dim=-1).mean(-1))
        scores = self.score(candidates.flatten(0, 1), context.repeat_interleave(3, 0)).reshape(b, 3)
        critic_loss = F.mse_loss(scores.float(), target_score)
        loss = .8*noise_loss + .2*critic_loss
        return loss, {'noise_mse': noise_loss.detach(), 'matching_score_mse': critic_loss.detach()}

    @torch.no_grad()
    def sample(self, batch, generator, candidates=3):
        context = self.context(batch['rgb'], batch['depth'], batch['history_valid']).repeat_interleave(candidates, 0)
        actions = torch.randn((len(context), self.horizon, 3), device=context.device, generator=generator)
        self.scheduler.set_timesteps(10, device=context.device)
        for t in self.scheduler.timesteps:
            timestep = t.expand(len(context))
            noise = self.predict_noise(actions, timestep, context)
            actions = self.scheduler.step(noise.float(), t, actions, generator=generator).prev_sample
        scores = self.score(actions, context).reshape(-1, candidates)
        trajectory = actions[..., :2].cumsum(1).reshape(-1, candidates, self.horizon, 2)/4
        return trajectory, scores
