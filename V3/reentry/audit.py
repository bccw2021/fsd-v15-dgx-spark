"""Second implementation from lossless arrays. Stricter overlaps are sensitivity analysis only."""
import argparse,json,math
from collections import defaultdict
from statistics import mean
from pathlib import Path
import numpy as np
from V3.evaluate import read,require,JOINT
from .identity import RUN,OLD
from V3.late.identity import RUN as PRIOR

def check(arm):
    base=read(OLD/'stable/metrics.json')
    m=read(RUN/arm/'metrics.json')
    byarm={'stable':OLD,'smooth':PRIOR,'daylight':RUN.parent/'v3-occlusion-20261214',arm:RUN}
    from V3.occlusion.evidence import REVIEW
    local={}
    assert len(base['keys'])==47 and base['keys']==m['keys']
    out={}
    per_turn={}
    for a,root in byarm.items():
        v=read(root/'vehicles'/f'{a}-scores.json')
        g=v['groups']['large_right']
        assert len(g['keys'])==5
        fw=[]; errors=[]; changed=[]; valid=0
        labels=read(root/a/'metrics.json') if a in ('smooth','daylight') else m
        for w in labels['windows']:
            key=w['key']
            folder=root/a/key
            actual=np.load(JOINT/'truth'/(key+'.npy'),allow_pickle=False)
            pred=np.load(folder/'rgb.npy',allow_pickle=False)
            assert actual.shape==pred.shape==(9,256,448,3)
            if key in REVIEW:
                for track,title,states,boxes in REVIEW[key]:
                    for idx,(state,box) in enumerate(zip(states,boxes),5):
                        if state not in 'VPC':continue
                        x,y,r,b=box
                        err=np.abs(pred[idx,y:b,x:r].astype(np.float64)-actual[idx,y:b,x:r])
                        row=local.setdefault(f'{key}-{track}-{idx}',dict(key=key,name=title,track=track,
                            frame=idx,state=state,box=box,pixels=int(err.size//3),mae={}))
                        row['mae'][a]=float(err.mean())
            assert np.array_equal(actual[0],np.load(folder/'input.npy',allow_pickle=False))
            with np.load(OLD/'stable'/key/'masks.npz') as ref,np.load(folder/'masks.npz') as trial:
                for region in ('outside','current','retrieved','void'):
                    require(np.array_equal(trial[region],ref[region]),'region changed')
                outside=ref['outside']
            if not np.array_equal(pred,np.load(OLD/'stable'/key/'rgb.npy',allow_pickle=False)):changed.append(key)
            for i,mask in enumerate(outside,1):
                err=pred[i].astype(np.float64)-actual[i]
                f=w['images'][a]['frames'][i-1]
                e=[abs(f['mae']-np.abs(err).mean()),abs(f['psnr_db']-10*np.log10(255**2/(err*err).mean())),0.]
                if mask.any():
                    e[2]=abs(np.abs(err[mask]).mean()-w['outside']['frames'][i-1]['metrics'][a]['mae'])
                    valid+=1
                errors.append(e)
        assert len(errors)==376 and np.max(errors)<1.e-7
        for i in range(8):
            frames=[w['frames'][i] for w in v['windows'] if w['key'] in g['keys']]
            assert len(frames)==5
            counts={field:sum(t[field] for t in frames) for field in ('real','predicted','matched')}
            tight=[sum(q['overlap']>=threshold for t in frames for q in t['pairs']) for threshold in (.50,.55,.60,.70)]
            assert counts['matched']==tight[0]
            fw.append(dict(t=i+1,**counts,strict=tight))
        for w in v['windows']:
            if w['key'] not in g['keys']:continue
            f=w['frames'][-1]
            per_turn.setdefault(w['key'],{})[a]=dict(real=f['real'],predicted=f['predicted'],
                hits=f['matched'],overlaps=[q['overlap'] for q in f['pairs']])
        out[a]=dict(frames=len(errors),with_outside=valid,max_error=np.max(errors,axis=0).tolist(),rgb_changed=changed,
                    by_time=fw,late_strict=np.sum([t['strict'] for t in fw[4:]],axis=0).tolist())
    assert len(local)==35
    out['local_errors']=list(local.values())
    out['track_means']={k:{a:mean(r['mae'][a] for r in local.values() if r['track']==k)
        for a in byarm} for k in sorted(set(r['track'] for r in local.values()))}
    out.update(thresholds=[.50,.55,.60,.70],end_by_turn=per_turn)
    return out

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('arm')
    cli.add_argument('--check',action='store_true')
    a=cli.parse_args()
    result=check(a.arm)
    dest=RUN/a.arm/'audit.json'
    code=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if a.check or dest.exists():require(dest.read_text()==code,'audit drift')
    else:dest.write_text(code)
    print(a.arm,result[a.arm]['frames'],'frames',result[a.arm]['max_error'],'t8',result[a.arm]['by_time'][-1])
