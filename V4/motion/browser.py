"""Verify the offline three-way comparison in headless Chromium, then export two cases."""
from pathlib import Path
from playwright.sync_api import sync_playwright

RUN = Path(__file__).resolve().parents[2] / 'runs/v41b-motion-20261228'


def check(page, write=True):
    page.wait_for_function("document.querySelectorAll('#frames img').length===3")
    assert page.locator('#win option').count() == 47
    assert 'curve-14' in page.locator('#win option:checked').inner_text()
    assert '756' in page.locator('#target').inner_text()
    assert 'undefined' not in page.locator('body').inner_text()
    assert page.locator('#charts svg').count() == 3
    arms=page.locator('#arm option').count()
    assert arms > 0
    for name,button,raw in [('curve-14','first',756),('curve-15','guard',606)]:
        page.locator('#'+button).click()
        page.wait_for_function(f"shown.w.key==='{name}' && shown.t===7")
        assert str(raw) in page.locator('#target').inner_text()
        for boxes in (False,True):
            for option in ('real','pred'):
                page.locator('#'+option).set_checked(boxes)
            assert bool(page.locator('#frames rect').count()) == boxes
            if write:
                # Screenshots are just annotations. Metrics always use the original arrays.
                filename = name+('-boxes' if boxes else '')+'.png'
                page.locator('#pair').screenshot(path=str(RUN/filename))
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
    page.locator('#win').select_option("1")
    page.wait_for_function("shown.w.key==='curve-15'")
    if arms>=2:
        page.locator('#arm').select_option("1")
        page.wait_for_function("shown.i===1")
    n=page.evaluate("""async () => {
      let total=0;
      async function verify(i,t,j,s) {
        $('win').value=i; $('slider').value=t; $('arm').value=j; $('stage').value=s;
        await render();
        const w=data.windows[i], imgs=[...document.querySelectorAll('#frames img')];
        const ids=[w.sides[0][s].hash,w.sides[j+1][s].hash,w.truth];
        if (!shown || shown.t!==t-1 || shown.stage!==s || shown.i!==j || shown.w.key!==w.key ||
            $('err').textContent || imgs.length!==3 ||
            !imgs.every((im,k)=>im.naturalWidth===448 && im.naturalHeight===256 &&
              im.src.endsWith(ids[k]+'-'+t+'.png')) ||
            !$('target').textContent.includes('目标原帧 '+w.raw[t]) ||
            $('pair').textContent.includes('undefined'))
          throw Error('bad render '+[i,t,j,s]);
        total++;
      }
      for (let i=0;i<47;i++)for (let t=1;t<=8;t++)await verify(i,t,0,'rgb');
      for (let j=0;j<data.arms.length;j++)for(let i=0;i<2;i++)
        for(const s of ['rgb','draft','wan']) for(let t=1;t<=8;t++)await verify(i,t,j,s);
      return total;
    }""")
    assert n == 376+48*arms
    page.set_viewport_size({'width':390,'height':844})
    assert page.evaluate('document.documentElement.scrollWidth <= 390')
    return n


def main():
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=['--no-sandbox'])
        page=browser.new_page(viewport={'width':1600,'height':1120})
        errors=[]
        page.on('pageerror', lambda x:errors.append(str(x)))
        page.on('requestfailed', lambda r:errors.append(r.url))
        page.goto((RUN/'viewer/index.html').as_uri())
        n=check(page)
        assert not errors, errors
        print('Chromium',browser.version,'synchronized renders',n,'errors',errors,
              'default',page.evaluate('data.arms[0]'))
        browser.close()


if __name__=='__main__':
    main()
