"""Prediction-only preprocessing. Open wide camera history; never access target or score arrays."""
from pathlib import Path
import hashlib
import time
import json
import argparse
import numpy as np
from .vehicle_detector import Detector

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/v3-memory-20261213'
OUT=RUN/'vehicles'
WIDE=ROOT/'runs/v2-camera-wide-20261213/wide'

def trace(packet,field,key,anchor,det):
    with np.load(packet,allow_pickle=False) as archive:
        wide=archive[field][-1]
        idx=int(archive['ids'][-1])
        when=float(archive['times'][-1])
    assert idx==anchor and wide.shape==(256,832,3)
    start=time.perf_counter()
    boxes=det(wide)
    seconds=time.perf_counter()-start
    return dict(key=key,boxes=[[*r['xyxy'],r['score']] for r in boxes],labels=[r['label'] for r in boxes],
                seconds=seconds,digest=hashlib.sha256(np.ascontiguousarray(wide)).hexdigest(),
                packet=str(packet.relative_to(ROOT)),array=f'{field}[-1]',shape=list(wide.shape),frame=idx,
                time_s=when,cutoff_only=True,model=det.info)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    det=Detector()
    OUT.mkdir(parents=True,exist_ok=True)
    records={}
    for source,field,splits in [(WIDE,'rgb',('replay',)),(RUN/'data','wide',('train',))]:
        rows=json.loads((source/'index.json').read_text())
        for row in rows:
            if row['split'] not in splits:continue
            key=row['key']
            assert key not in records
            info=trace(source/(key+'.npz'),field,key,row['anchor'],det)
            path=OUT/('cutoff-'+key+'.json')
            if args.check or path.exists():
                match=json.loads(path.read_text())
                info['seconds']=match['seconds']
                assert info==match and 0<info['seconds']<100
            else:
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
                tmp.replace(path)
            records[key]=info['seconds']
            if key=='curve-01':print(key,info,flush=True)
    assert len(records)==79
    print(len(records),np.percentile(list(records.values()),[50,95]))

if __name__=='__main__':main()
