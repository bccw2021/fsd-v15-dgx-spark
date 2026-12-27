"""Equivalent FFN projection paths for a frozen FlashRender. No model weight mutation."""
from contextlib import contextmanager,ExitStack
from unittest.mock import patch

import torch

def project(x,w,b,mode):
    a=x.reshape(-1,x.size(-1))
    if mode=='broadcast':
        # Stride zero is deliberate. No dense allocation for the broadcast bias.
        y=torch.addmm(b.expand(a.size(0),w.size(0)),a,w.T)
    elif mode=='transpose':
        y=torch.addmm(b[:,None],w,a.T).T.contiguous()
    else:raise ValueError(mode)
    return y.reshape(*x.shape[:-1],w.size(0))

@contextmanager
def optimize(model,mode='broadcast',verify=None):
    def bind(layer,index):
        original=layer.forward
        def forward(x):
            if (torch.is_grad_enabled() or x.dtype!=torch.bfloat16 or not x.is_cuda
                  or tuple(x.shape)!=(1,2688,8960) or layer.bias is None):
                return original(x)
            y=project(x,layer.weight,layer.bias,mode)
            if verify is not None:
                ref=original(x)
                verify.append((index,(y!=ref).sum(),(y.float()-ref.float()).abs().max()))
            return y
        return forward
    with ExitStack() as stack:
        for i,b in enumerate(model.ctx.engine.dit.blocks):
            stack.enter_context(patch.object(b.ffn[2],'forward',bind(b.ffn[2],i)))
        yield
