"""Separate adjacent-window timing. Does not enter the main 47-window numbers."""
from pathlib import Path
import numpy as np
from V3.common import sha,read,save,stamp,digest
from V3.drive import replay_cases
from .worker import RUN
from .rolling import Bank
from .history import slots

def run(model,name='guarded'):
    data=RUN/'overlap'
    path=RUN/(name+'.json')
    assert not path.exists()
    index=read(data/'index.json')['items']
    slots(model)
    rows=[]
    bank=Bank(model)
    for r in replay_cases():
        key=r['key']
        stream=(r['route'],r['folder'],r['video_sha256'])
        cache=index[key]
        bank.reset()
        first=stamp()
        if cache['used']:
            f=data/(key+'.npz')
            assert sha(f)==cache['sha'] and r['video_sha256']==cache['video_sha'] and r['anchor']==cache['last_id']+10
            with np.load(f,allow_pickle=False) as old:
                images,ids,times,K=[old[k] for k in ('rgb','ids','times','K')]
            assert ids.max()==cache['last_id']
            bank.encode_prior(stream,images,ids,times,K)
        ready=stamp()
        batches=[]
        def collect(i,batch):
            batches.append((i,stamp(),batch))
        m,d,rgb,fields,masks,draft=bank.predict(key,emit=collect)
        end=stamp()
        assert [item[0] for item in batches]==[1,5]
        assert np.array_equal(np.concatenate([item[2] for item in batches]),rgb[1:])
        s=m['stream']
        hit=s['prior']['cache_ids']
        assert hit==(ids[4:].tolist() if cache['used'] else [])
        if cache['used']:
            assert np.array_equal(times[4:],s['prior']['timestamps'][:12])
        assert d['cutoff_frame']==r['anchor']
        det=m['seconds']['detector_cpu']
        elapsed=dict(first4=batches[0][1]-ready+det,last_batch=batches[1][1]-ready+det,
                     end=end-ready+det,end_observed=end-ready,prior_plus_end=end-first+det)
        ref=read(RUN/'fast'/key/'result.json')
        chk={n:m[n]==ref[n] for n in ('input_sha256','wide_sha256','rgb_sha256','draft_sha256')}
        chk.update({n:m['trace'][n]==ref['trace'][n] for n in ('source_sha256','latent_sha256','target_c2w_m','camera_hashes','noise_sha256','control')})
        old=read(RUN/'fast'/key/'driver.json')
        chk['driver']=all(d[n]==old[n] for n in d if n not in ('at','shared'))
        chk['shared']=d['shared']['sha256']==old['shared']['sha256']
        chk['frames']=np.array_equal(rgb,np.load(RUN/'fast'/key/'rgb.npy'))
        assert all(chk.values()),(key,chk)
        rows.append(dict(key=key,eligible=cache['used'],prior_load_and_compute=ready-first,
                    elapsed=elapsed,stream=s,seconds=m['seconds'],driver_frame=d['cutoff_frame'],
                    current_wall_including_setup_and_postcheck=end-ready+m['seconds']['detector_cpu'],
                    reference=sha(RUN/'fast'/key/'result.json'),equal=chk))
        print('overlap',key,len(hit),round(m['seconds']['total'],4),round(elapsed['end'],4),flush=True)
    save(path,dict(sha=sha(data/'index.json'),rows=rows,
                   scripts={f.name:sha(f) for f in Path(__file__).parent.glob('*.py') if f.name in ('bench.py','rolling.py','history.py','engine.py')}))
