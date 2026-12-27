"""Time only causal prefix creation with and without identical earlier groups."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
import torch
from V3.common import read,sha,digest,stamp
from V3.drive import replay_cases,_observed
from scripts.depthpro2_streaming_uve import StreamingDepthPro2UVE
from .history import slots
from .rolling import Bank

DATA=Path('runs/v4-stream-20261221/overlap')

def run():
    cases=replay_cases()
    net=StreamingDepthPro2UVE()
    model=NS(ctx=NS(driver=NS(encoder=net)),cases={r['key']:r['source'] for r in cases})
    index=read(DATA/'index.json')['items']
    slots(model)
    bank=Bank(model)
    rows=[]
    for r in cases:
        key=r['key']
        stream=(r['route'],r['folder'],r['video_sha256'])
        item=index[key]
        if not item['used']: continue
        f=DATA/(key+'.npz')
        assert sha(f)==item['sha'] and r['video_sha256']==item['video_sha']
        with np.load(f,allow_pickle=False) as old:
            prior=[old[k] for k in ('rgb','ids','times','K')]
        obs,hist,wide=_observed(r['source'])
        assert key==hist.key and digest(obs['rgb'][:12])==item['overlap_sha']
        data=dict(key=key,order=['reuse','fresh'] if len(rows)%2 else ['fresh','reuse'])
        expected=None
        for arm in data['order']:
            bank.reset()
            if arm=='reuse':bank.encode_prior(stream,*prior)
            start=stamp()
            prefix=bank.prepare(stream,key,obs,wide)
            elapsed=stamp()-start
            hits=prefix.receipt['cache_ids']
            assert hits==(obs['ids'][:12].tolist() if arm=='reuse' else [])
            assert len(prefix.entries)==18 and max(prefix.receipt['timestamps'])<prefix.final
            # Hash on the host after timing. Include all features AND recent depths.
            checks=[(token, {k:digest(t) for k,t in group.items()}) for token,group in prefix.entries.values()]
            if expected is None:expected=checks
            assert expected==checks
            data[arm]=elapsed
        data['digest']=digest(np.frombuffer(json.dumps(expected).encode(),np.uint8))
        print(json.dumps(data),flush=True)
        rows.append(data)
    assert len(rows)==43
    print('paired',len(rows),'faster',sum(r['reuse']<r['fresh'] for r in rows),
          {k:np.percentile([r[k] for r in rows],[50,95]).tolist() for k in ['fresh','reuse']},flush=True)

if __name__=='__main__':run()
