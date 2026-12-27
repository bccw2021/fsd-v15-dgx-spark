"""Exercise the V4 static page with CPU Chromium and no HTTP endpoint."""
from __future__ import annotations

from playwright.sync_api import sync_playwright

from V3.evaluate import require
from .viewer import DEST


def check(folder=DEST, screenshot=None):
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=['--disable-gpu'])
        page=browser.new_page(viewport=dict(width=1512,height=975))
        page.set_default_timeout(6500)
        page.on('pageerror',lambda exc:errors.append(str(exc)))
        page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        page.on('request',lambda req:errors.append(req.url) if not req.url.startswith('file:') else None)
        page.goto((folder/'index.html').resolve().as_uri())
        get=page.locator

        def ready():
            page.wait_for_selector('#state[data-state=ready]')
            require(get('.wide').count()==4 and get('#times [aria-pressed=true]').count()==1,'frame layout')
            require(page.evaluate("""() => cols.every(n=>{
                const v=views[n],post=mode==='heat'&&n!=='truth'?'-heat':'';
                const ends='/'+key+'/'+n+post+'-'+(idx+1)+'.png';
                return v.img.src.endsWith(ends)&&v.img.naturalWidth===448
                &&v.img.naturalHeight===256&&$('clock').textContent===fnum(idx)+' 秒'
            })"""), 'stale or unmatched target')
        ready()
        if screenshot:page.screenshot(path=str(screenshot))
        require(get('#segment option').count()==47 and get('#segment').input_value()=='curve-05' and
                '+0.8' in get('#clock').inner_text(),'initial selection')
        require(get('#step option').count()==32 and get('#trend circle').count()==32,'training chart')
        require('7 / 14' in get('#cars').inner_text() and '30 / 60' in get('#cars').inner_text(),
                'wrong reference denominator')
        page.mouse.move(0,0)
        before=get('.close').first.screenshot()
        get('#left').click()
        require(get('.close').first.screenshot()!=before,'unchanged zoom')
        get('#zoom').click()
        require(get('.close:visible').count()==0,'zoom')
        get('.wide').first.click()
        require(get('.close:visible').count()==4,'click to zoom')
        for mode in ('cars','outside','heat','rgb'):
            get(f'[data-mode={mode}]').click()
            ready()
            require(page.evaluate('mode')==mode,'wrong overlay')
        for name,scope in [('regular',23),('junction',5),('worst',5),('changed',5)]:
            get('#'+name).click()
            ready()
            require(get('#segment option').count()==scope,'invalid subset')
        for group,size in [('original',23),('curves',24),('large',7),('large_right',5),('all',47)]:
            get('#group').select_option(group)
            ready()
            require(get('#segment option').count()==size and f'{size} 窗' in get('#aggregate').inner_text(),'aggregate')
        get('#times button').first.click()
        page.keyboard.press('ArrowLeft')
        ready()
        require('+0.8' in get('#clock').inner_text(),'previous frame')
        get('#play').click()
        page.wait_for_timeout(700)
        get('#play').click()
        ready()
        require('+0.8' not in get('#clock').inner_text(),'loop')
        # Trigger actual change handlers on the full 47 x 8 timeline. The render
        # ticket must finish the right image set before exposing a new timestamp.
        count=page.evaluate("""async () => {
            let checked=0;
            const done=async()=>{
              for(let i=0;i<1000 && $('state').dataset.state==='loading';i++)
                await new Promise(resolve=>setTimeout(resolve,3));
              if($('state').dataset.state!=='ready')throw Error('render error');
            };
            for(const k of groups.all.keys){
              $('segment').value=k;$('segment').dispatchEvent(new Event('change'));
              await done();
              if(!data.preview){
                if($('gates').hidden||$('gates').dataset.key!==k)throw Error('wrong control '+k);
                for(const [i,id] of ['early','late'].entries()){
                  const pixels=$(id).getContext('2d').getImageData(0,0,28,16).data;
                  if(cases[k].control.blocks[i].grid.some((v,j)=>Math.abs(pixels[4*j]-(20+235*v/255))>.51))
                    throw Error('gate data mismatch '+k);
                }
              }
              for(let i=0;i<8;i++){
                $('times').children[i].click();await done();
                if(key!==k||idx!==i||!cols.every(a=>views[a].img.src.endsWith('/'+k+'/'+a+'-'+(i+1)+'.png'))
                 ||!$('meta').textContent.includes('目标原帧 '+cases[k].targets[i]+'　'))
                    throw Error('misaligned '+k+' '+i);
                checked++;
              }
            }
            return checked;
        }""")
        require(count==376,'incomplete display')
        for option in get('#loss option').all():
            get('#loss').select_option(option.get_attribute('value'))
            require(get('#trend circle').count()==32,'missing steps')
        get('#step').select_option('31')
        require('第 32 步' in get('#train-info').inner_text(),'last step')
        for width in (360,420,768,1024,1280,1490,1920):
            page.set_viewport_size(dict(width=width,height=900))
            require(page.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),f'overflow at {width}')
        browser.close()
    require(not errors,errors)
    print('Chromium passed. 47 × 8 paired frames, four modes, local only, 32 steps, 7 widths.')


if __name__=='__main__':
    check()
