"""Read-only replay of the V4 controller on the frozen history. No label access."""
from statistics import median
import argparse
import json
import torch
from V3.common import read,sha,stamp,digest,save
from V3.memory import gate
from V4.region.replay import Model
from V4.region.worker import RUN as OLD
from .predict import forecast,code_files
from .worker import RUN


def paired(model,keys,verify=True,alternate=True):
    rows=[]
    for key in keys:
        for i,enabled in enumerate((True,False,True,True,False) if alternate else (True,)):
            if enabled:
                meta,_,rgb,_,_=forecast(model,model.cases[key],'adaptive')
                folder=RUN/'adaptive'/key
                assert digest(rgb)==meta['rgb_sha256']
            else:
                meta=model.predict(key)['meta']
                folder=OLD/'region'/key
            if verify:
                ref=read(folder/'result.json')
                for k in ('seed','input_sha256','wide_sha256','history','draft_sha256','rgb_sha256','steps'):
                    assert meta[k]==ref[k],(key,k)
                for k in ('method','source_sha256','target_c2w_m','latent_sha256','noise_sha256','camera_hashes','control'):
                    assert meta['trace'][k]==ref['trace'][k],(key,k)
            row=dict(key=key,mode='adaptive' if enabled else 'region',warmup=alternate and i==0,
                     seconds=meta['seconds'],checked=verify,sha=meta['rgb_sha256'])
            print(json.dumps(row),flush=True)
            rows.append(row)
    result={}
    for key in keys:
        values=[r for r in rows if r['key']==key and not r['warmup']]
        result[key]={arm:median(r['seconds']['total'] for r in values if r['mode']==arm)
                     for arm in sorted(set(r['mode'] for r in values))}
    return dict(keys=keys,rows=rows,times=result)

def measure(model,*keys):
    assert not (RUN/'paired.json').exists()
    d=paired(model,list(keys))
    save(RUN/'paired.json',dict(**d,code=code_files('adaptive'),script=sha(__file__)))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('keys',nargs='+')
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--paired',action='store_true')
    args=cli.parse_args()
    t=stamp()
    model=Model()
    model.gate=gate.restore('cuda')
    print('initialization_s',stamp()-t)
    report=paired(model,args.keys,verify=args.verify,alternate=args.paired)
    print('median_seconds',report['times'])
if __name__=='__main__':main()
