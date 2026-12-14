"""Detector evidence for MONITORING ONLY. Run on the host after replay is sealed."""
from __future__ import annotations
import argparse
import numpy as np
from .vehicle_cutoff import OUT,RUN,ROOT
from .vehicle_detector import Detector
from .vehicle_labels import write_metadata
from V3.evaluate import read,sha,pixels,checked_rgb,JOINT
from V3.viewer import digest

SENSOR=ROOT/'runs/v3-turn-20261213/sensor'
ARMS=('sensor','long','track','focus')
SIDES=('truth',)+ARMS

def selected():
    d=read(SENSOR/'metrics.json')['windows']
    assert len(d)==len({w['key'] for w in d})==47
    return d

def load(case,side):
    key=case['key']
    if side=='truth':
        clip=pixels(JOINT/'truth'/(key+'.npy'))
        assert digest(clip)==case['truth_sha256'] and digest(clip[0])==case['input_sha256']
    else:
        assert side in ARMS
        path=(SENSOR if side=='sensor' else RUN/side)/key
        info=read(path/'result.json')
        assert info['seed']==17 and info['key']==key and info['route']==case['route']
        assert info['history'][-1]==case['cutoff'] and info['input_sha256']==case['input_sha256']
        _,clip=checked_rgb(path,info)
        if side=='sensor':
            assert digest(clip)==case['rgb_sha256']
    return clip

def get_record(side,check=False,redetect=False):
    path=OUT/(side+'-boxes.json')
    rows=selected()
    if path.exists() and not redetect:
        cached=read(path)
        assert cached['side']==side and cached['model']==Detector().info
        assert len(cached['windows'])==len(rows)
        for case in rows:
            w=cached['windows'][case['key']]
            assert w['digest']==digest(load(case,side)) and w['route']==case['route']
            assert len(w['frames'])==8
        return cached
    detector=Detector()
    record=dict(side=side,model=detector.info,windows={})
    for i,case in enumerate(rows):
        clip=load(case,side)
        boxes=[detector(im) for im in clip[1:]]
        record['windows'][case['key']]=dict(digest=digest(clip),route=case['route'],frames=boxes)
        if (i+1)%10==0:print(side,i+1,flush=True)
    write_metadata(path,record,check)
    print(side,'boxes',sum(len(f) for w in record['windows'].values() for f in w['frames']),flush=True)
    return record

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('sides',nargs='+',choices=SIDES)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    for side in args.sides:get_record(side,args.check,redetect=True)
