"""Exercise the real local service, verifying the server's raw RGB against the displayed canvas."""
from pathlib import Path
import hashlib,json,time,sys
from urllib.request import urlopen
import numpy as np
from PIL import Image
import io
from playwright.sync_api import sync_playwright
from .inputs import RUN
URL='http://127.0.0.1:8782'
def fetch(path):return json.load(urlopen(URL+path,timeout=8))
def check():
    target=RUN/'online-proof'
    target.mkdir(exist_ok=True)
    stop=time.monotonic()+180
    while fetch('/api/catalog')['worker']!='ready':
        if time.monotonic()>stop:raise RuntimeError('GPU worker not ready')
        time.sleep(1)
    with sync_playwright() as pw:
        b=pw.chromium.launch(headless=True)
        p=b.new_page(viewport={'width':1450,'height':1010})
        errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
        p.goto(URL);p.wait_for_selector('#sources button')
        for m,trajectory,src in [('fine','pan_right',['night']),('dense','orbit_left',['day']),('fast','pan_left',['day','nuscenes'])]:
            dest=target/(m+'.json')
            if dest.exists():
                print('Already verified',m,flush=True);continue
            p.wait_for_function('document.querySelector("#health").dataset.state==="ready"',timeout=60000)
            p.click('#compare [data-key="one"]')
            p.click('#sources [data-id="'+src[0]+'"]')
            if len(src)>1:p.click('#compare [data-key="multi"]')
            p.click(f'#modes [data-key="{m}"]')
            p.select_option('#trajectory',trajectory);p.fill('#seed','17')
            previous=fetch('/api/catalog')['history']
            with p.expect_response('**/api/jobs') as response:p.click('#run')
            j=response.value.json()
            assert [q['source'] for q in j['items']]==src and j['mode']==m and j['trajectory']==trajectory
            print(m,j['id'],'submitted',flush=True)
            deadline=time.monotonic()+240
            while time.monotonic()<deadline:
                x=fetch('/api/jobs/'+j['id'])
                if x['finished']:break
                time.sleep(.7)
            assert x['finished'] and all(it['stage']=='ready' for it in x['items']),[i['error'] for i in x['items']]
            p.wait_for_function("document.querySelector('#play').textContent.includes('暂停')",timeout=10000)
            p.click('#play')
            receipt=dict(id=j['id'],mode=m,trajectory=trajectory,seed=j['seed'],items=[],chromium=b.version)
            for i,it in enumerate(x['items']):
                info=it['result']['info']
                assert info['internal']==(121 if m=='dense' else 61) and info['trace']['clean']
                assert bool(info['trace']['correction'])==(m!='fast')
                assert len(info['trace']['commits'])==(16 if m=='dense' else 8)
                assert info['trace']['inactive_nonzero_t']==0
                assert info['history']==(1 if src[i]=='nuscenes' else 16)
                assert info['frames']==61
                receipt['items'].append(dict(source=src[i],wall_s=it['published']['at']-j['created'],inference_s=it['result']['inference_s'],
                    video_s=it['published']['encode_s'],rgb_sha=info['rgb_sha'],times=info['seconds'],frames=[]))
            for t in (0,4,30,60):
                p.locator('#timeline').evaluate('(e,t)=>{e.value=t;e.dispatchEvent(new Event("input"))}',t)
                p.wait_for_function('t=>document.querySelector("#pos").textContent.startsWith("第 "+t+" / 60")',arg=t)
                import base64
                for i,item in enumerate(receipt['items']):
                    rgb=np.load(RUN/'live/jobs'/j['id']/str(i)/'rgb.npy',mmap_mode='r')[t]
                    uri=p.locator('#cards canvas').nth(i).evaluate('e=>e.toDataURL()')
                    pic=np.array(Image.open(io.BytesIO(base64.b64decode(uri.split(',')[1]))).convert('RGB'))
                    assert np.array_equal(rgb,pic),(i,m,t)
                    item['frames'].append(dict(index=t,pixel_sha256=hashlib.sha256(pic).hexdigest()))
                if t==4:p.screenshot(path=str(target/(m+'.png')),full_page=True)
            assert not errors,errors
            dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
            print(m,[(e['source'],round(e['wall_s'],2)) for e in receipt['items']],flush=True)
        b.close()
if __name__=='__main__':check()
