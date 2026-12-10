"""CPU real-inventory metadata check. No sample payload loader or CUDA use."""
from pathlib import Path
import copy
import json
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from types import SimpleNamespace
import train_miniworld_residual_perceptual_pilot as r

def main():
    torch.set_num_threads(2)
    data=ROOT/'runs/miniworld-optimize-20261207'
    inv,_unused_loader=r.data_access(data,'optimize')
    _metric,identity=r.load_metric(ROOT/'.deps/miniworld')
    identity={**identity,'device':'cuda','training_compute':'FP32 forward with gradients to input only'}
    configs={};arms={}
    for arm in r.ARMS:
        args=SimpleNamespace(data_run=data,parent=data/'deterministic-residual/training/checkpoint-2048.pt',
            prior_cache=data/'static-prior-train',arm=arm,metadata_only=True)
        config,ids,parent,_priors=r.config_for(args,inv,identity,require_preflight=False)
        configs[arm]=config
        arms[arm]={'status':'passed','parent_sha256':config['warm_start']['sha256'],
            'parent_training_audit':config['parent_training_audit'],'windows':len(ids),
            'chosen':r.chosen_tasks(ids,inv),'weights':{k:config['residual'][k] for k in
                ('velocity_weight','rgb_weight','perceptual_weight')},
            'parent_state_sha256':{k:r.state_digest(parent[k]) for k in r.STATE_KEYS}}
        del parent
    a,b=copy.deepcopy([configs[x] for x in r.ARMS])
    for c in (a,b):
        c.pop('arm');c.pop('loss');c['residual'].pop('perceptual_weight')
    if a!=b or arms['control']['parent_state_sha256']!=arms['perceptual4']['parent_state_sha256']:
        raise ValueError('Unplanned paired configuration or parent state difference')
    if torch.cuda.is_initialized():raise RuntimeError('CPU metadata initialized CUDA')
    result={'schema':'miniworld-residual-perceptual-pilot-cpu-metadata-v1','status':'passed',
        'cuda_initialized':False,'gpu_used':False,'payload_loader_called':False,
        'test_payloads_read':False,'global_update_interval':[r.START,r.END],'new_updates':r.END-r.START,
        'arms':arms,'only_loss_weight_and_arm_description_differ':True,
        'code_sha256':{name:r.sha256(ROOT/name) for name in r.SOURCES},
        'metadata_entry_sha256':r.sha256(Path(__file__)),
        'manifest_sha256':inv['manifest_sha256'],'cache_index_sha256':inv['cache_index_sha256'],
        'limitation':'Metadata is not a GPU preflight or a trained result; formal training still requires same-arm passed preflight'}
    out=data/'residual-perceptual-pilot-code-validation/metadata.json'
    if out.exists():raise FileExistsError(out)
    r.atomic_json(out,result)
    print(json.dumps({'status':'passed','cuda_initialized':False,'arms':list(arms),
        'parent_sha256':arms['control']['parent_sha256'],'output':str(out),'sha256':r.sha256(out)}))

if __name__=='__main__':main()
