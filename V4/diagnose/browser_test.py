"""Local Chromium checks. Never contacts a server or deployed inference process."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

RUN=Path(__file__).resolve().parents[2]/'runs/v41-diagnose-20261228'
with sync_playwright() as pw:
    browser=pw.chromium.launch(args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1872,'height':1190})
    errors=[]
    page.on('pageerror',lambda x:errors.append(str(x)))
    page.on('requestfailed',lambda r:errors.append(str(r.url)))
    page.goto((RUN/'viewer/index.html').as_uri())
    page.wait_for_function("document.querySelectorAll('#rows img').length === 8")
    assert page.locator('#win option').count()==47
    assert page.locator('#arm option').count()==4
    assert 'curve-15' in page.locator('#win option:checked').inner_text()
    assert '606' in page.locator('#target').inner_text()
    page.locator('#real').uncheck()
    page.locator('#pred').uncheck()
    page.locator('#rows').screenshot(path=str(RUN/'curve-15.png'))
    page.locator('#real').check()
    page.locator('#pred').check()
    page.locator('#rows').screenshot(path=str(RUN/'curve-15-boxes.png'))
    page.locator('#rows .pic').first.click()
    assert page.locator('dialog').is_visible()
    page.locator('#close').click()
    page.locator('#play').click()
    page.wait_for_function("document.querySelector('#time').textContent.includes('0.1')")
    page.locator('#play').click()
    # Await each real render, not just the selector values.
    count=page.evaluate("""async () => {
      let n=0;
      async function check(i,t,a,b) {
        $('arm').value=a; $('win').value=i; $('slider').value=t; $('direct').checked=b;
        await render();
        const images=[...document.querySelectorAll('#rows img')];
        if (images.length!==8 || !images.every(x=>x.naturalWidth===448 && x.naturalHeight===256)
            || current.w.key!==data.windows[i].key || current.t!==t-1 || current.w.before!==b
            || current.w.arm!==a || images[3].src!==images[7].src
            || !images[3].src.endsWith(data.windows[i].truth+'-'+t+'.png')
            || (b && !images[2].src.endsWith(data.windows[i].direct.hash+'-'+t+'.png'))
            || $('err').textContent) throw Error('bad render '+[i,t,a,b]);
        n++;
      }
      for(let i=0;i<47;i++)for(let t=1;t<=8;t++)await check(i,t,data.arms[0],false);
      for(let i=0;i<47;i++)await check(i,8,data.arms[0],true);
      for(const a of data.arms.slice(1)) for(let t=1;t<=8;t++)await check(0,t,a,false);
      return n;
    }""")
    assert count==447 and not errors,errors
    page.evaluate('''async () => {
        $('arm').value=data.arms[0]; $('direct').checked=false;
        $('win').value=data.windows.findIndex(w=>w.key==='curve-14');$('slider').value=8;
        await render()
    }''')
    assert '756' in page.locator('#target').inner_text()
    page.locator('#rows').screenshot(path=str(RUN/'curve-14-failure.png'))
    page.set_viewport_size({'width':390,'height':844})
    assert page.evaluate('document.documentElement.scrollWidth<=390')
    print('Chromium',browser.version,'renders',count,'errors',errors,'default',page.evaluate('data.arms[0]'))
    browser.close()
