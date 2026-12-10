"""Map the shared observed Depth Pro 2 feature to the current Wan image latent."""
from pathlib import Path
import torch
from torch import nn

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "training/seed/best.pt"


class SeedMapper(nn.Module):
    """A per-patch readout and a learned local correction, at native grid size."""

    def __init__(self, hidden=64):
        super().__init__()
        self.register_buffer("center", torch.zeros(1, 384, 1, 1))
        self.register_buffer("scale", torch.ones(1, 384, 1, 1))
        self.readout = nn.Conv2d(384, 48, 1, bias=False)
        self.position_bias = nn.Parameter(torch.zeros(1, 48, 16, 28))
        self.local = nn.Sequential(nn.Conv2d(384, hidden, 1), nn.SiLU(),
                                   nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(hidden, 48, 1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self, feature):
        if feature.ndim != 4 or tuple(feature.shape[1:]) != (384, 16, 28):
            raise ValueError("Expected shared F in [batch,384,16,28] layout")
        x = (feature.float() - self.center) / self.scale
        return (self.readout(x) + self.position_bias + self.local(x)).unsqueeze(2)


def load_seed_mapper(device="cpu", checkpoint=DEFAULT_WEIGHTS):
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    if state["kind"] != "v2-observed-feature-to-wan-seed-v1":
        raise ValueError("Unexpected seed-mapper checkpoint")
    model = SeedMapper(**state["architecture"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device=device).eval().requires_grad_(False)
