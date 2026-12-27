"""Offline bindings to the unmodified checkout's actual WanVideoPipeline.__call__.

Bypass network downloads, the training-only VGGT loss and automatic captioning.
Use the already resident, bitwise source-verified CLIP and Wan VAE. The generator
is built independently from the upstream class and the HF cache, without V3 modules.
"""
import ast,sys,types,importlib
from pathlib import Path
from unittest.mock import patch
import torch
from safetensors.torch import load_file
from V3.common import sha,read,save,ROOT,asset,stamp
from V3.flash import PROMPT
RUN=ROOT/'runs/v3-official-20261214'
REF=read(RUN/'upstream.json')
S=ROOT/REF['source']
HF=Path('/hf/snapshots')/REF['hf']

def packages(context):
    # Do not import the model zoo. Unavailable download methods must fail closed.
    def disabled(*args,**kwargs):
        raise RuntimeError('offline inference does not fetch models')
    def package(name,**attrs):
        m=types.ModuleType(name)
        m.__path__=[str(S/name.replace('.','/'))]
        vars(m).update(attrs)
        sys.modules[name]=m
        return m
    class FixedText:
        def __init__(self,**kwargs):pass
        def encode_prompt(self,text,positive,device):
            assert (positive and text==PROMPT) or (not positive and text=='')
            # Inference mode 'any' never reads the negative context.
            return context if positive else torch.zeros_like(context)
    package('diffsynth')
    package('diffsynth.models',ModelManager=disabled)
    package('diffsynth.pipelines')
    package('diffsynth.prompters',WanPrompter=FixedText)
    scope=types.ModuleType('modelscope')
    scope.snapshot_download=disabled
    with patch.dict(sys.modules,{'modelscope':scope}):
        utils=importlib.import_module('diffsynth.utils')
    sys.modules['diffsynth.utils']=utils
    return importlib.import_module('diffsynth.pipelines.wan_video_new')

def adjust():
    # Retain the checkout's routine verbatim, without executing the training imports.
    import torch.nn as nn
    from copy import deepcopy
    f=S/'flashrender_utils/model_utils.py'
    src=f.read_text()
    node,=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='adjust_to_FlashRender']
    ns=dict(torch=torch,nn=nn,deepcopy=deepcopy)
    exec(compile(ast.get_source_segment(src,node),str(f),'exec'),ns)
    return ns['adjust_to_FlashRender']

def pipe_for(ctx):
    if hasattr(ctx,'pipe'):return ctx.pipe
    for n,f in REF['files'].items():
        assert sha(S/f['path'])==sha(ROOT/'V3/vendor'/n)==f['sha256']
    for name,h in REF['entry'].items():assert sha(S/name)==h
    upstream=packages(ctx.e.context)
    from diffsynth.models.utils import init_weights_on_device
    pi=upstream.WanVideoPipeline(device='cuda',torch_dtype=torch.bfloat16)
    p=HF/'onpolicy_epoch_5.safetensors'
    assert sha(p)==REF['checkpoints'][p.name]['sha256']
    base=load_file(str(asset('diffusion_pytorch_model.safetensors')))
    weights,cfg=upstream.WanModel.state_dict_converter().from_civitai(base)
    with init_weights_on_device():m=upstream.WanModel(**cfg)
    m.load_state_dict(weights,strict=True,assign=True)
    before=set(m.state_dict())
    m=adjust()(m,None,training=False)
    raw=load_file(str(p))
    delta={k:v for k,v in raw.items() if not k.startswith('alignment_loss.')}
    missing,extra=m.load_state_dict(delta,strict=False,assign=True)
    assert not extra and set(missing)==before-set(delta)
    pi.dit=m.to(device='cuda',dtype=torch.bfloat16).requires_grad_(False).eval()
    pi.vae=ctx.e.vae
    pi.image_encoder=ctx.e.image
    pi.text_encoder=torch.nn.Identity()  # activates the fixed, pre-encoded text interface
    pi.eval()
    other=ctx.e.dit.state_dict()
    count=0
    for name,t in pi.dit.state_dict().items():
        k=name.replace('control_adapter.','control_adapter.base.')
        assert torch.equal(t,other[k]),name
        count+=1
    info=dict(commit=REF['commit'],class_path=str(Path(upstream.__file__).relative_to(ROOT)),
        weights=p.name,sha256=REF['checkpoints'][p.name]['sha256'],overlay=len(delta),
        retained=len(missing),matched_to_bare_v3=count,actual_parameters=sum(t.numel() for t in m.parameters()),
        context='fixed V3 positive embedding; any ignores negative',new_model=True,vram_offload=False)
    save(RUN/'loaded.json',info)
    print('upstream loaded',info,flush=True)
    ctx.pipe=pi
    return pi
