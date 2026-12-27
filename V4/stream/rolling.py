"""Causal reuse of complete four-frame feature groups across successive requests."""
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from unittest.mock import patch
from V3 import drive
import numpy as np
import torch
from V3.common import digest,stamp
from .history import Prefix,fingerprint,slots

LOCK=Lock()

def group_signature(stream,images,ids,times,K):
    if not stream or len(ids)!=4 or len(times)!=4 or len(images)!=4:
        raise ValueError('incomplete camera group')
    if (not np.all(np.diff(ids)==2) or not np.all(np.abs(np.diff(times)-.1)<=.035)
          or not np.isfinite(K).all() or K.shape!=(3,3) or min(K[0,0],K[1,1])<=0 or not np.issubdtype(ids.dtype,np.integer)):
        raise ValueError('missing frame, gap or invalid intrinsics')
    if images.shape!=(4,256,448,3) or images.dtype!=np.uint8:
        raise ValueError('changed crop')
    return stream,tuple(map(int,ids)),tuple(map(float,times)),digest(K),digest(images)

class Bank:
    """At most four camera groups. No key or value tensor crosses a group reset."""
    def __init__(self,model):
        self.model=model
        self.cache=OrderedDict()
        self.session=None
        self.latest=None

    def reset(self):
        self.cache.clear()
        self.session=self.latest=None

    def begin(self,stream,ids,times,K):
        # Accept a cut every five nominal 10 Hz observations. A different
        # cadence or replay is a cache miss, never a stale-context read.
        if (len(ids)!=16 or len(times)!=16 or
                not np.all(np.diff(ids)==np.tile([2,2,2,4],4)[:-1]) or
                not np.all(np.abs(np.diff(times)-np.diff(ids)*.05)<=.035)):
            self.reset()
            raise ValueError('invalid observation history')
        session=(stream,digest(K))
        if (self.session!=session or self.latest is None or
                ids[-1]-self.latest[0]!=10 or abs(times[-1]-self.latest[1]-.5)>.035):
            self.reset()
        self.session=session
        self.latest=(int(ids[-1]),float(times[-1]))

    def keep(self,key,features):
        self.cache[key]=features
        self.cache.move_to_end(key)
        while len(self.cache)>4:self.cache.popitem(last=False)

    @torch.no_grad()
    def encode_prior(self,stream,images,ids,times,K):
        """Run the preceding request's UVE alone, including the full final group."""
        with LOCK:
            try:
                self._encode(stream,images,ids,times,K)
            except Exception:
                self.reset()
                raise

    def _encode(self,stream,images,ids,times,K):
        self.begin(stream,ids,times,K)
        graphs=slots(self.model)
        for i in range(0,16,4):
            g=slice(i,i+4)
            k=group_signature(stream,images[g],ids[g],times[g],K)
            if i<12 and k in self.cache:continue
            f=[graphs[448,i==12].run(j,images[i+j],float(K[0,0]))['features'] for j in range(4)]
            self.keep(k,f)

    @torch.no_grad()
    def prepare(self,stream,key,obs,wide):
        """Prepare strict ancestors. Pixel data for the cutoff are not inspected."""
        graphs=slots(self.model)
        ids,times,K=obs['ids'],obs['times'],obs['K']
        self.begin(stream,ids,times,K)
        pre=Prefix()
        pre.key=key
        pre.final=float(times[-1])
        fx=float(K[0,0])
        hits=[]
        work=[]
        for i in range(0,12,4):
            start=stamp()
            g=slice(i,i+4)
            sig=group_signature(stream,obs['rgb'][g],ids[g],times[g],K)
            feats=self.cache.get(sig)
            if feats is None:
                feats=[graphs[448,False].run(j,obs['rgb'][i+j],fx)['features'] for j in range(4)]
                self.keep(sig,feats)
            else:
                hits.extend(map(int,ids[g]))
            for j in range(4):
                token=fingerprint(obs['rgb'][i+j],times[i+j],key,fx)
                pre.add(i//4,j,token,dict(features=feats[j]))
            work.append(stamp()-start)
        for i in range(12,15):
            start=stamp()
            for label,width,image in ((3,448,obs['rgb'][i]),('wide',832,wide[i-12])):
                token=fingerprint(image,times[i],key,fx)
                pre.add(label,i-12,token,graphs[width,True].run(i-12,image,fx))
            work.append(stamp()-start)
        pre.receipt=dict(cutoff=int(ids[-1]),ids=list(map(int,ids[:-1])),timestamps=times[:-1].tolist(),
                         cutoff_s=pre.final,cache_ids=hits,work_s=work,wide_ids=list(map(int,ids[-4:-1])))
        return pre

    def predict(self,key,emit=None):
        """Read once under the same lock as regular forecasts. Never trust a caller's crop."""
        from .engine import forecast
        with LOCK:
            try:
                graph=slots(self.model)[448,True]
                r,= [r for r in drive.replay_cases() if r['key']==key]
                stream=(r['route'],r['folder'],r['video_sha256'])
                source=self.model.cases[key]
                if r['source']!=source:
                    raise ValueError('stream identity changed')
                obs,hist,wide=drive._observed(source)
                if hist.key!=key or r['anchor']!=obs['ids'][-1]:
                    raise ValueError('wrong input record')
                pre=self.prepare(stream,key,obs,wide)
                imgs,K,ids,times=obs['rgb'],obs['K'],obs['ids'],obs['times']
                token=group_signature(stream,imgs[-4:],ids[-4:],times[-4:],K)
                expected=fingerprint(imgs[-1],times[-1],key,K[0,0])
                last=[]
                reads=[]
                run=graph.run
                def packet(request):
                    if reads or request!=source:
                        raise ValueError('unexpected second or different observation')
                    reads.append(request)
                    return obs,hist,wide
                def collect(slot,rgb,focal):
                    if slot!=3 or last or fingerprint(rgb,pre.final,key,focal)!=expected:
                        raise ValueError('different cutoff or repeated group')
                    row=run(slot,rgb,focal)
                    last.append(row['features'])
                    return row
                def deliver(start,batch):
                    if len(last)!=1 or len(reads)!=1:
                        raise ValueError('cutoff not verified before delivery')
                    emit(start,batch)
                with patch.object(graph,'run',collect), patch.object(drive,'_observed',packet):
                    result=forecast(self.model,key,pre=pre,emit=deliver if emit is not None else None)
                if len(last)!=1 or len(reads)!=1:
                    raise ValueError('missing cutoff')
                self.keep(token,[pre.entries[3,j][1]['features'] for j in range(3)]+last)
                return result
            except Exception:
                self.reset()
                raise
