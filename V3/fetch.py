"""Fetch only public inference assets. Verify against pinned Hugging Face blob IDs."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import hashlib, json, os, shutil, subprocess, time, sys
V=Path(__file__).resolve().parent
OUT=V.parent/'weights/FlashRender'
ROWS=json.loads((V/'weights.json').read_text())
def path(r):
    return OUT/('adapter' if r['repo'].startswith('byeongjun') else 'wan')/r['name']
def valid(r,p):
    if not p.is_file() or p.stat().st_size!=r['length']:return False
    if r['sha256']:
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==r['sha256']
    return hashlib.sha1(('blob %d\0'%r['length']).encode()+p.read_bytes()).hexdigest()==r['git']
def fragment(r,p,start,end):
    part=p.with_name(p.name+f'.part.{start}')
    if part.exists() and part.stat().st_size==end-start+1:return part
    url=r['repo']+'/resolve/'+r['revision']+'/'+r['name']
    primary='https://www.modelscope.cn/models/PAI/Wan2.1-Fun-V1.1-1.3B-Control-Camera/resolve/master/'+r['name']
    endpoints=['https://hf-mirror.com/'+url,'https://huggingface.co/'+url] if 'byeongjun' in r['repo'] else [primary,primary,'https://hf-mirror.com/'+url]
    for n in range(12):
        result=subprocess.run(['curl','-sSfL','--connect-timeout','12','--max-time','95','--speed-limit','20000','--speed-time','22','-D','-','--range',f'{start}-{end}','-o',str(part),endpoints[n%len(endpoints)]],capture_output=True)
        if result.returncode==0 and part.exists() and part.stat().st_size==end-start+1:
            if r['length']==end+1-start or f"bytes {start}-{end}/{r['length']}" in result.stdout.decode('latin1'):return part
        time.sleep(min(n+1,5))
    raise RuntimeError((r['name'],start,end,result.returncode))
def download(r,workers,chunk):
    p=path(r)
    if valid(r,p): print('verified',p.name,flush=True);return
    if p.exists():raise FileExistsError(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    cache=Path(os.environ.get("HF_HUB_CACHE",Path(os.environ.get("HF_HOME",Path.home()/".cache/huggingface"))/"hub"))
    source=cache/("models--"+r["repo"].replace("/","--"))/"blobs"/(r["sha256"] or r["git"])
    if valid(r,source):
        tmp=p.with_name(p.name+'.cached')
        shutil.copyfile(source,tmp)
        if not valid(r,tmp):raise ValueError('cache changed')
        tmp.rename(p)
        print("verified local cache",p.name,flush=True)
        return
    starts=list(range(0,r['length'],chunk))
    parts={}
    print('start',p,r['length'],flush=True)
    with ThreadPoolExecutor(workers) as pool:
        futures={pool.submit(fragment,r,p,x,min(x+chunk,r['length'])-1):x for x in starts}
        for i,f in enumerate(as_completed(futures),1):
            parts[futures[f]]=f.result()
            if i%10==0:print(p.name,i,len(starts),flush=True)
    tmp=p.with_name(p.name+'.join')
    with tmp.open('wb') as f:
        for x in starts:f.write(parts[x].read_bytes())
    if not valid(r,tmp):raise ValueError(('hash failed',p))
    tmp.rename(p)
    for f in parts.values():f.unlink()
    print('verified',p.name,flush=True)
if __name__=='__main__':
    if '--check' in sys.argv:
        bad=[r['name'] for r in ROWS if not valid(r,path(r))]
        if bad:raise SystemExit('missing or invalid: '+repr(bad))
        print('all assets verified')
    else:
        for row in sorted(ROWS,key=lambda x:x['length']):
            is_model='byeongjun' in row['repo']
            if len(sys.argv)>1 and ('adapter' if is_model else 'wan') not in sys.argv:continue
            download(row,8 if is_model else 7,(6 if is_model else 32)<<20)
