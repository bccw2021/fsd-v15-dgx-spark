"""NavDP downstream adaptation accepting verified Depth Pro 2 patch tokens."""
import torch
from torch import nn

from scripts.navdp_intern_model import NavDPIntern
from scripts.navdp_intern_data import InternWindows, CAMERAS


class DepthProInternWindows(InternWindows):
    def __init__(self, root, split, require_depthpro=True):
        super().__init__(root, split)
        if require_depthpro and self.manifest['identity'].get('encoder') != 'Depth Pro 2-S':
            raise ValueError('This experiment requires newly encoded Depth Pro 2 features')
        if require_depthpro and not self.manifest.get('paired_windows_verified'):
            raise ValueError('Depth Pro 2 cache has not passed paired-window verification')

    def __getitem__(self, index):
        value = super().__getitem__(index)
        record = self.records[self.items[index][0]]
        value['camera_index'] = torch.tensor(CAMERAS.index(record['camera']))
        return value


class NavDPDepthPro2(NavDPIntern):
    """Frozen external UVE + trainable token adapter, fusion and diffusion head.

    Depth ViT encodes observed depth only; it is not a second RGB backbone.
    The same class can consume the old features in the controlled baseline.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rgb_adapter = nn.Linear(384, 384)
        self.camera_embedding = nn.Embedding(len(CAMERAS), 384)
        nn.init.eye_(self.rgb_adapter.weight)
        nn.init.zeros_(self.rgb_adapter.bias)
        nn.init.zeros_(self.camera_embedding.weight)

    def context(self, rgb, depth, history_valid, camera_index=None):
        # Mask before projection: NaN in a missing frame cannot contaminate attention.
        rgb = rgb.masked_fill(~history_valid[:, :, None, None], 0)
        rgb = self.rgb_adapter(rgb)
        if camera_index is not None:
            rgb = rgb + self.camera_embedding(camera_index)[:, None, None]
        return super().context(rgb, depth, history_valid)

    def training_loss(self, batch):
        # Supply camera identity without mutable per-batch model state.
        adapted = dict(batch)
        adapted['rgb'] = batch['rgb'].masked_fill(~batch['history_valid'][:, :, None, None], 0)
        if 'camera_index' in batch:
            # Parent dispatches through context(), which then applies the adapter.
            # Use a context argument through the local forwarding helper below.
            return self._with_camera(batch, training=True)
        return super().training_loss(adapted)

    def _with_camera(self, batch, training, generator=None, candidates=3):
        # Camera embedding can be added before the linear adapter; both are
        # trainable and this keeps the parent diffusion equations unchanged.
        value = dict(batch)
        clean = batch['rgb'].masked_fill(~batch['history_valid'][:, :, None, None], 0)
        value['rgb'] = clean + self.camera_embedding(batch['camera_index'])[:, None, None]
        return (super().training_loss(value) if training else super().sample(value, generator, candidates))

    @torch.no_grad()
    def sample(self, batch, generator, candidates=3):
        if 'camera_index' in batch:
            return self._with_camera(batch, False, generator, candidates)
        return super().sample(batch, generator, candidates)
