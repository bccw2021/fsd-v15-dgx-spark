"""Record and enforce a fixed compiler runtime around unchanged evaluators.

The caller sets environment variables before Python starts. This wrapper never
changes weights, sampler math, reference arrays, partitions or acceptance gates.
Each launch has a separate immutable-on-completion sibling JSON record.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import sys

ROOT=Path(__file__).resolve().parents[1]
ALLOWED={'diagnose_miniworld_partition_parity.py','evaluate_miniworld_perceptual4_compiled.py',
    'evaluate_miniworld_sealed_test.py'}
CACHE=ROOT/'runs/miniworld-optimize-20261207/deterministic-compiler-cache'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    original=list(sys.argv)
    if len(original)<4 or original[1] not in ALLOWED:raise ValueError('Explicit approved evaluator entry required')
    entry=ROOT/'scripts'/original[1];arguments=original[2:]
    if arguments.count('--out')!=1:raise ValueError('Exactly one fresh output is required')
    out=Path(arguments[arguments.index('--out')+1]).resolve()
    if not out.is_relative_to(ROOT/'runs/miniworld-optimize-20261207'):raise ValueError('Output outside experiment')
    launch=out.with_name(out.name+'.launch.json')
    expected={'PYTHONHASHSEED':'17','TORCHINDUCTOR_DETERMINISTIC':'1',
        'TORCHINDUCTOR_CACHE_DIR':str(CACHE/'inductor'),'TRITON_CACHE_DIR':str(CACHE/'triton')}
    actual={k:os.environ.get(k) for k in expected}
    if actual!=expected:raise ValueError('Set deterministic/private-cache environment before process startup')
    if launch.exists() or out.exists():raise FileExistsError('Preserve every launch and evaluation attempt')
    import torch
    import torch._inductor.config as config
    import torch._inductor.runtime.triton_heuristics as heuristics
    if config.deterministic is not True:raise ValueError('Installed compiler ignored deterministic mode')
    record={'schema':'miniworld-deterministic-compiler-launch-v1','status':'running',
        'created_utc':datetime.now(timezone.utc).isoformat(),'command':shlex.join([sys.executable,*original]),
        'entry':str(entry.relative_to(ROOT)),'entry_sha256':digest(entry),'wrapper_sha256':digest(__file__),
        'environment':actual,'inductor_deterministic':config.deterministic,'torch_version':torch.__version__,
        'compiler_source_sha256':{str(p):digest(p) for p in (Path(config.__file__),Path(heuristics.__file__))},
        'output':str(out.relative_to(ROOT)),'cuda_initialized_before_entry':torch.cuda.is_initialized(),
        'scope':'Compiler reduction schedule determinism; does not claim all CUDA operators deterministic'}
    launch.parent.mkdir(parents=True,exist_ok=True)
    with launch.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    sys.argv=[str(entry),*arguments]
    try:
        runpy.run_path(str(entry),run_name='__main__')
        record['status']='complete'
    except BaseException as error:
        record.update(status='failed',error_type=type(error).__name__,error=str(error));raise
    finally:
        record['finished_utc']=datetime.now(timezone.utc).isoformat()
        record['inductor_deterministic_after_entry']=config.deterministic
        tmp=launch.with_suffix('.json.tmp');tmp.write_text(json.dumps(record,indent=2)+'\n');os.replace(tmp,launch)


if __name__=='__main__':main()
