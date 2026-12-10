"""Check position interpolation equivalence on the actual trained depth encoder."""
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.navdp_online_model import positional_interpolation_cpu
from scripts.navdp_depthpro2_model import NavDPDepthPro2

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
checkpoint = torch.load(ROOT / 'runs/depthpro2-uve-20261203/intern-navdp/best.pt',
                        map_location='cpu', weights_only=False)
model = NavDPDepthPro2(**checkpoint['settings']['model']).cuda()
model.load_state_dict(checkpoint['model'])
encoder = model.depth_encoder
x = torch.empty(1, 257, 384, device='cuda', dtype=torch.bfloat16)
a = encoder.interpolate_pos_encoding(x, 224, 224)
b = positional_interpolation_cpu(encoder, x, 224, 224)
torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)
# The interpolation must remain trainable despite its CPU computation.
model.zero_grad(set_to_none=True)
b.float().square().mean().backward()
gradient = encoder.pos_embed.grad
assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
result = {'passed': True, 'source': 'best epoch4 trained checkpoint positional embedding',
          'CPU_vs_CUDA_forward_max_abs': float((a.float()-b.float()).abs().max()),
          'positional_gradient_finite_nonzero': True, 'same_state_dict_shapes': True,
          'scope': 'small deterministic positional interpolation only; RGB UVE unchanged'}
p = ROOT / 'runs/online-replay-20261204/position-verification.json'
p.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
