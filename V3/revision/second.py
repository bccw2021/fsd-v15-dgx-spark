"""Acquire the stage-2 comparison weight, without writing to the user's HF cache."""
import os
from pathlib import Path
from V3.fetch import download,valid,path
from V3.common import read,save
from .paths import RUN,OLD

def spec():
    index=read(OLD.parent/'huggingface.co-byeongjun-park.json')
    row=next(x for x in index['siblings'] if x['rfilename']=='meanflow_epoch_20.safetensors')
    assert index['sha']=='a9a76386c7b5331b86d9f540ec0988fd29b60df0'
    assert row['lfs']['sha256']=='17928eb068db1a118d00d0c82275c8d1094813250ff7133b7df213ba9efa8168'
    return dict(name=row['rfilename'],repo=index['id'],revision=index['sha'],length=row['size'],
                sha256=row['lfs']['sha256'],git=row['blobId'])

def main():
    r=spec()
    p=path(r)
    p.parent.mkdir(parents=True,exist_ok=True)
    cache=Path.home()/'.cache/huggingface/hub/models--byeongjun-park--FlashRender/blobs'/r['sha256']
    partial=cache.with_suffix('.incomplete')
    chunk=6<<20
    if partial.exists() and not p.exists():
        # Read complete fragments only. The assembled file is *never* used before its LFS digest matches.
        with partial.open('rb') as f:
            for start in range(0,partial.stat().st_size-chunk+1,chunk):
                b=f.read(chunk)
                if len(b)!=chunk or not b.strip(b'\0'):break
                part=p.with_name(p.name+'.part.'+str(start))
                if not part.exists():part.write_bytes(b)
    download(r,8,chunk)
    assert valid(r,p)
    save(RUN/'stage2.json',r)
if __name__=='__main__':main()
