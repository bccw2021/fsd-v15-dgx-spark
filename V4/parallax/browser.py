"""Read-only Chromium checks, with annotated stills for the local C report."""
from pathlib import Path
from playwright.sync_api import sync_playwright

RUN = Path(__file__).resolve().parents[2]/'runs/v41c-depth-20261230'


def check(page,write=True):
    page.wait_for_function("document.querySelectorAll('#frames img').length===3")
    assert page.locator('#win option').count()==47
    assert page.locator('#charts svg').count()==3
    assert page.locator('#summary tbody tr').count()==2
    assert 'curve-14' in page.locator('#win option:checked').inner_text()
    assert '756' in page.locator('#target').inner_text()
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    arms=page.locator('#arm option').count()
    assert arms>0
    for name,button,raw in [('curve-14','first',756),('curve-23','small',536),('curve-15','guard',606)]:
        page.locator('#'+button).click()
        page.wait_for_function(f"shown.w.key==='{name}' && shown.t===7 && shown.stage==='rgb'")
        assert str(raw) in page.locator('#target').inner_text()
        for suffix in ('','-boxes','-road'):
            for option in ('real','pred'):
                page.locator('#'+option).set_checked(suffix=='-boxes')
            page.locator('#road').set_checked(suffix=='-road')
            assert bool(page.locator('#frames rect').count())==(suffix=='-boxes')
            if suffix=='-road':
                assert page.evaluate("""[...document.querySelectorAll('#frames svg')].every((svg,j)=>{
                    const refs=Number(shown.w.points[7].length>0);
                    const model=Number((shown.sides[j]?.frames[7].points.length||0)>0);
                    return svg.querySelectorAll('path').length===refs+model;
                })""")
            else:
                assert page.locator('#frames path').count()==0
            if write:
                page.locator('#pair').screenshot(path=str(RUN/(name+suffix+'.png')))
    page.locator('#first').focus()
    page.keyboard.press('1')
    page.wait_for_function("shown.w.key==='curve-14'")
    page.keyboard.press('2')
    page.wait_for_function("shown.w.key==='curve-15'")
    page.keyboard.press('r')
    assert not page.locator('#road').is_checked()
    page.keyboard.press('ArrowLeft')
    page.wait_for_function("shown.t===6")
    page.keyboard.press('ArrowRight')
    page.wait_for_function("shown.t===7")
    if page.locator('#fail').is_enabled():
        page.locator('#fail').click()
        page.wait_for_function("misses(shown.w) && shown.stage==='rgb' && shown.t===7")
    page.locator('#frames .pic').first.click()
    assert page.locator('#zoom').is_visible()
    page.locator('#close').click()
    page.locator('#play').click()
    page.wait_for_function("shown.t===0")
    page.locator('#play').click()
    page.locator('#stage').select_option('draft')
    page.wait_for_function("shown.stage==='draft'")
    page.locator('#prev').click()
    page.wait_for_function("shown.t===7")
    page.locator('#next').click()
    page.wait_for_function("shown.t===0")
    page.locator('#win').select_option('1')
    page.wait_for_function("shown.w.key==='curve-15'")
    if arms>1:
        page.locator('#arm').select_option('1')
        page.wait_for_function("shown.i===1")
    n=page.evaluate("""async () => {
      let count=0;
      async function verify(i,t,j,s) {
        $('win').value=i; $('slider').value=t; $('arm').value=j; $('stage').value=s;
        await render();
        const w=data.windows[i], imgs=[...document.querySelectorAll('#frames img')];
        const hashes=[w.sides[0][s].hash,w.sides[j+1][s].hash,w.truth];
        if (!shown || shown.t!==t-1 || shown.stage!==s || shown.i!==j || shown.w.key!==w.key ||
            $('error').textContent || imgs.length!==3 ||
            !imgs.every((im,k)=>im.naturalWidth===448 && im.naturalHeight===256 &&
              im.src.endsWith(hashes[k]+'-'+t+'.png')) ||
            !$('target').textContent.includes('目标原帧 '+w.raw[t]) ||
            /undefined|NaN/.test($('pair').textContent+$('summary').textContent))
          throw Error('bad render '+[i,t,j,s]);
        count++;
      }
      for (let i=0;i<47;i++)for(let t=1;t<=8;t++)await verify(i,t,0,'rgb');
      $('road').checked=true;
      for (let j=0;j<data.arms.length;j++)for(let i=0;i<2;i++)
        for(const s of ['rgb','draft','wan'])for(let t=1;t<=8;t++)await verify(i,t,j,s);
      return count;
    }""")
    assert n==376+48*arms
    page.set_viewport_size({'width':390,'height':844})
    page.locator('#first').click()
    page.wait_for_function("shown.w.key==='curve-14' && shown.t===7 && shown.stage==='rgb'")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert page.evaluate("""[...document.querySelectorAll('#frames figure')].every((fig,j,arr)=>
             !j || fig.offsetTop>=arr[j-1].offsetTop+arr[j-1].offsetHeight)""")
    page.locator('#guard').click()
    page.wait_for_function("shown.w.key==='curve-15'")
    return n


def main():
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=['--no-sandbox'])
        page=browser.new_page(viewport={'width':1600,'height':1120})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('requestfailed',lambda r:errors.append(r.url))
        page.goto((RUN/'viewer/index.html').as_uri())
        n=check(page)
        assert not errors,errors
        print('Chromium',browser.version,'synchronized renders',n,'widths 1600 and 390',
              'errors',errors,'default',page.evaluate('data.arms[0]'))
        browser.close()


if __name__=='__main__':
    main()
