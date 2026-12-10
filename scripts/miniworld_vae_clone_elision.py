"""Reversible inference-only removal of four Wan Up-block input copies.

Only Up_ResidualBlock's initial x.clone() is elided. Every temporal-cache clone,
operator, branch and decoder schedule is retained. This is a measured candidate,
not a claim of CUDA exactness or acceleration.
"""
from __future__ import annotations

from contextlib import contextmanager
from types import MethodType
import torch
from torch import nn


def _tensors(model):
    return tuple((kind,name,id(t),t._version,tuple(t.shape),str(t.dtype),str(t.device))
        for kind,values in (('parameter',model.named_parameters()),('buffer',model.named_buffers()))
        for name,t in values)


def _methods(model):
    return tuple((name,id(m),'forward' in m.__dict__,id(m.__dict__.get('forward')))
        for name,m in model.named_modules())


def _known_forward(module, allow_fused):
    function=getattr(module.forward,'__func__',module.forward)
    if function is type(module).forward:return True
    if allow_fused:
        from benchmark_miniworld_decoder_rms_compile import rms_silu,identity_forward
        from miniworld.vae.wan22_vae import RMS_norm
        if type(module) is nn.SiLU and function is identity_forward:return True
        if (type(module) is RMS_norm and getattr(function,'__qualname__','')=='fused_rms_silu.<locals>.norm_forward'
                and function.__code__.co_filename==rms_silu.__code__.co_filename
                and function.__globals__.get('rms_silu') is rms_silu):return True
    return False


@contextmanager
def elide_up_residual_input_clones(model, *, allow_fused_rms_silu=False):
    """Temporarily replace only the four actual Up-block forwards.

    An immutable, frozen eval Wan model is required. Calls with grad enabled
    reject; dense contiguous NCTHW or channels-last-3d tensors use the new path.
    Other strides delegate unchanged to the original clone path because clone
    can change a non-dense view's layout. Optional known RMS/SiLU fusion is the
    already audited runtime implementation, not arbitrary overridden forwards.
    """
    from miniworld.vae.wan22_vae import (Up_ResidualBlock,ResidualBlock,Resample,
        RMS_norm,CausalConv3d,Upsample,DupUp3D,Decoder3d)
    if (model.training or type(model.decoder) is not Decoder3d
            or any(m.training for m in model.decoder.modules())
            or any(p.requires_grad for p in model.parameters())):
        raise ValueError('Use frozen official eval Wan decoder for inference only')
    blocks=[(name,m) for name,m in model.decoder.named_modules() if type(m) is Up_ResidualBlock]
    if len(blocks)!=4:raise ValueError('Expected exactly four official Up residual blocks')
    allowed={Up_ResidualBlock,ResidualBlock,Resample,RMS_norm,CausalConv3d,Upsample,DupUp3D,
        nn.Sequential,nn.SiLU,nn.Dropout,nn.Identity,nn.Conv2d}
    import torch.nn.modules.module as module_api
    if any(getattr(module_api,k,{}) for k in ('_global_forward_hooks','_global_forward_pre_hooks',
            '_global_backward_hooks','_global_backward_pre_hooks')):
        raise ValueError('Global module hooks are outside this immutable inference scope')
    for _,block in blocks:
        if not len(block.upsamples) or type(block.upsamples[0]) is not ResidualBlock:
            raise ValueError('A real first residual block must allocate the main result')
        for child in block.modules():
            if (type(child) not in allowed or not _known_forward(child,allow_fused_rms_silu)
                    or any(getattr(child,k,{}) for k in ('_forward_hooks','_forward_pre_hooks',
                        '_backward_hooks','_backward_pre_hooks'))
                    or getattr(child,'inplace',False)):
                raise ValueError('Unknown, hooked or inplace Up-block operation is unsupported')
    before=_tensors(model);methods_before=_methods(model.decoder)
    saved=[(block,'forward' in block.__dict__,block.__dict__.get('forward'),block.forward) for _,block in blocks]
    original={id(block):method for block,_,_,method in saved}
    names={id(block):name for name,block in blocks}
    layouts={}
    info={'schema':'miniworld-up-residual-clone-elision-v1','blocks':[name for name,_ in blocks],
        'calls':0,'elided_clones':0,'fallback_calls':0,'elided_input_bytes':0,
        'layouts':[],'allow_known_fused_rms_silu':bool(allow_fused_rms_silu),
        'temporal_cache_clones_removed':False,'decoder_schedule_changed':False,
        'parameters_or_modules_replaced':False,'restored':False,'model_tensors_unchanged':False,
        'module_forwards_restored':False,'gpu_parity_or_speed_verified':False,
        'scope':'Inference only; initial Up-block clone alone; non-contiguous layouts use original path'}

    def forward(self,x,feat_cache=None,feat_idx=[0],first_chunk=False):
        if torch.is_grad_enabled() or self.training:
            raise ValueError('Clone elision is inference-only and requires disabled gradients')
        info['calls']+=1
        supported=(isinstance(x,torch.Tensor) and x.ndim==5 and
            (x.is_contiguous() or x.is_contiguous(memory_format=torch.channels_last_3d)))
        if not supported:
            info['fallback_calls']+=1
            return original[id(self)](x,feat_cache,feat_idx,first_chunk)
        info['elided_clones']+=1;info['elided_input_bytes']+=x.numel()*x.element_size()
        key=(names[id(self)],tuple(x.shape),tuple(x.stride()),str(x.dtype),str(x.device),bool(first_chunk))
        if key not in layouts:
            layouts[key]={'block':key[0],'shape':list(key[1]),'stride':list(key[2]),'dtype':key[3],
                'device':key[4],'first_chunk':key[5],'calls':0}
            info['layouts'].append(layouts[key])
        layouts[key]['calls']+=1
        x_main=x
        for module in self.upsamples:
            x_main=module(x_main,feat_cache,feat_idx)
        if self.avg_shortcut is not None:
            x_shortcut=self.avg_shortcut(x,first_chunk)
            return x_main+x_shortcut
        return x_main

    # Preserve even the official mutable feat_idx default object. Actual stream
    # decoding passes its own index list on every call.
    forward.__defaults__=Up_ResidualBlock.forward.__defaults__
    try:
        for block,_,_,_ in saved:block.forward=MethodType(forward,block)
        yield info
    finally:
        for block,had_override,prior,_ in reversed(saved):
            if had_override:block.forward=prior
            else:del block.forward
        info['restored']=all(('forward' in block.__dict__) is had and
            (not had or block.__dict__['forward'] is previous) for block,had,previous,_ in saved)
        info['model_tensors_unchanged']=_tensors(model)==before
        info['module_forwards_restored']=_methods(model.decoder)==methods_before
        if not all(info[k] for k in ('restored','model_tensors_unchanged','module_forwards_restored')):
            raise RuntimeError('Decoder clone context mutation detected after restoration')
