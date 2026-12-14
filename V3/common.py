from pathlib import Path
import hashlib, json, time
import numpy as np
import torch

V=Path(__file__).resolve().parent
ROOT=V.parent
RUN=ROOT/'runs/v3-flashrender-20261213'
W=ROOT/'weights/FlashRender'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):
    if torch.is_tensor(x):
        x=x.detach().contiguous().cpu().view(torch.uint8).numpy()
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(p)
def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()
def check_vendor():
    cfg=read(V/'vendor/upstream.json')
    for k,r in cfg['files'].items():
        if sha(V/'vendor'/k)!=r['sha256']:raise ValueError('source mismatch '+k)
    return cfg['commit']
def asset(filename,repo=None):
    from .fetch import ROWS,valid,path
    row=next(r for r in ROWS if r['name']==filename and (not repo or r['repo']==repo))
    p=path(row)
    if not valid(row,p):raise ValueError('missing or corrupt '+str(p))
    return p
