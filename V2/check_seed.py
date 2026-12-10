"""Recompute selected A(F)'s development MSE in NumPy and swap only observed features."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch

if __package__:
    from .seed_mapper import load_seed_mapper
    from .train_seed import sha, dump
else:
    from seed_mapper import load_seed_mapper
    from train_seed import sha, dump


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path(__file__).resolve().parent/'training/seed')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    plan=json.loads((args.run/'plan.json').read_text())
    metrics=json.loads((args.run/'metrics.json').read_text())
    index=Path(plan['source_index'])
    if sha(index)!=plan['index_sha256'] or sha(args.run/'best.pt')!=metrics['best_sha256']:
        raise ValueError('Artifact identity differs')
    model=load_seed_mapper('cpu',args.run/'best.pt')
    rows=sorted(json.loads((args.run/'samples.json').read_text())['dev'],key=lambda r:(r['route'],r['sample_id']))
    routes=sorted({r['route'] for r in rows})
    if len(routes)<2:raise ValueError('Cross-route control requires multiple routes')
    byroute=defaultdict(list)
    features={};labels={}
    for row in rows:
        f=index.parent/row['file']
        if sha(f)!=row['sha256']:raise ValueError(row['file'])
        s=torch.load(f,weights_only=True,map_location='cpu',mmap=True)
        byroute[row['route']].append(row['sample_id'])
        features[row['sample_id']]=s['uve_features'][-1:].clone()
        labels[row['sample_id']]=s['initial_latent'].numpy().astype(np.float64)
    results=[]
    with torch.inference_mode():
        for route in routes:
            donor_route=routes[(routes.index(route)+1)%len(routes)]
            for ix,sid in enumerate(byroute[route]):
                donor=byroute[donor_route][ix%len(byroute[donor_route])]
                r={'route':route,'sample_id':sid,'swapped_donor':donor,'donor_route':donor_route}
                for key,input_id in [('correct',sid),('swapped',donor)]:
                    pred=model(features[input_id]).numpy()
                    r[key+'_mse']=float(np.square(pred.astype(np.float64)-labels[sid]).mean())
                results.append(r)
    def equal(key):
        return float(np.mean([np.mean([r[key] for r in results if r['route']==route]) for route in routes]))
    correct=equal('correct_mse')
    if not np.isclose(correct,metrics['selected_dev_route_equal_mse'],atol=1e-6,rtol=0):
        raise ValueError('Independent CPU score differs')
    summary={'status':'passed','scope':'same 32 development windows; independent accumulation/other CPU thread count, same teacher and A checkpoint.',
             'comparison':'Change only observed F to the same within-route rank from the next route sorted by identifier (cyclic). A receives no RGB, CAN or future labels.',
             'correct_route_equal_mse':correct,'swapped_route_equal_mse':equal('swapped_mse'),'windows':results,
             'source_sha256':sha(Path(__file__)),'trained_mapper_sha256':metrics['best_sha256']}
    if args.out:
        if args.out.exists():raise FileExistsError(args.out)
        dump(args.out,summary)
    print('correct',correct,'swapped',summary['swapped_route_equal_mse'])
if __name__=='__main__': main()
