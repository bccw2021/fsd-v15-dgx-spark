"""Exercise the exported local comparison UI with Chromium. No network or GPU."""
from __future__ import annotations
from playwright.sync_api import sync_playwright
from V3.evaluate import require
from .viewer import ORDER, TARGET


def check(folder=TARGET, screenshot=None):
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=['--disable-gpu'])
        page=browser.new_page(viewport=dict(width=1512,height=1000))
        page.set_default_timeout(5000)
        page.on('pageerror',lambda exc:errors.append(str(exc)))
        page.on('console',lambda msg:errors.append(msg.text) if msg.type=='error' else None)
        page.on('request',lambda req:errors.append(req.url) if not req.url.startswith('file:') else None)
        page.goto((folder/'index.html').as_uri())
        get=page.locator

        def ready():
            page.wait_for_selector('#status[data-state=ready]')
            require(get('#views .cell').count()==5 and get('#views canvas.full').count()==5,
                    'frame count')
            require(get('#plots svg').count()==2,'missing plots')
            require(get('#times [aria-pressed="true"]').count()==1,'current time')
            required=page.evaluate('''() => [...document.querySelectorAll(".cell")].every(
              (n,i)=>n.dataset.arm===selected[i] && showing[i].img.src.endsWith(
                "/"+key+"/"+selected[i]+"-"+time+".png") && showing[i].img.naturalWidth===448)''')
            require(required,'stale, misaligned or missing frame')
        ready()
        if screenshot is not None:page.screenshot(path=str(screenshot))
        require(get('#segment').input_value()=='curve-05' and '+0.8' in get('#clock').inner_text(),
                'initial scene')
        require(get('#views .cell[data-kind=observed]').count()==1
                and get('#views .cell[data-kind=causal]').count()==3,
                'causal boundary')
        require(get('#segment option').count()==len(ORDER),'missing scene')
        require(get('#shift tbody tr').count()==4 and get('#shift tbody td').count()==36
                and '8.00°' in get('#registered').inner_text(),'missing alignment profile')
        require('3 / 7' in get('#angle-summary').inner_text() and
                '0.004°' in get('#angle-summary').inner_text(),'wrong joint angle scope')
        get('#retake').click()
        ready()
        require(get('#views .cell[data-arm=source]').count()==1 and
                get('#views .cell[data-arm=high]').count()==1,'retake link')
        get('#presets button').first.click()
        ready()
        require(get('#views .cut:visible').count()==5,'missing crops')
        before=get('.cell:first-child .cut').screenshot()
        get('#right').click()
        require(get('.cell:first-child .cut').screenshot()!=before,'crop unchanged')
        get('#zoom').uncheck()
        require(not get('.cut:visible').count(), 'cannot hide crop')
        get('.cell:first-child .full').click()
        require(get('#zoom').is_checked() and get('.cut:visible').count()==5,'click to zoom')
        for button in get('#presets button').all():
            button.click()
            ready()
            if button.inner_text()=='只读历史':
                require(get('#views .cell[data-kind=observed]').count()==0,
                        'future images appeared in predictions')
            if button.inner_text()=='看视觉修正':
                require(page.evaluate("selected.join(',')==='truth,draft,anchor,bypass,'+data.candidate"),
                        'wrong ablation view')
            if button.inner_text()=='高清同草稿':
                require(page.evaluate("selected.join(',')==='truth,draft,native,anchor,'+data.candidate"),
                        'wrong common draft view')
        get('#presets button').first.click()
        ready()
        for name in get('.cell:last-child option').all():
            value=name.get_attribute('value')
            get('.cell:last-child select').select_option(value)
            ready()
            require(get('.cell:last-child').get_attribute('data-arm')==value,'switch model')
        get('#presets button').first.click()
        ready()
        for k in ORDER:
            get('#segment').select_option(k)
            ready()
            require(k in get('#status').inner_text(),'window switch')
            for j in range(8):
                get('#times button').nth(j).click()
                ready()
                require(f'+0.{j+1}' in get('#clock').inner_text(),'frame switch')
        get('#group').select_option('large_right')
        require('5 个大右转' in get('#scope').inner_text(),'aggregate denominator')
        require('7 / 14' in get('#aggregate').inner_text() and '30 / 60' in get('#aggregate').inner_text(),
                'mismatched anchor recall')
        get('#play').click()
        page.wait_for_timeout(800)
        get('#play').click()
        ready()
        require('+0.8' not in get('#clock').inner_text(),'playback')
        get('#times button').first.click()
        page.keyboard.press('ArrowLeft')
        ready()
        require('+0.8' in get('#clock').inner_text(), 'frame wrap')
        for width in (360,400,768,1024,1152,1440,1920):
            page.set_viewport_size(dict(width=width,height=864))
            require(page.evaluate('document.documentElement.scrollWidth<=innerWidth+1'), f'overflow {width}')
        browser.close()
    require(not errors,errors)
    print('Chromium passed: 7 windows x 8 frames, all modes, local-only playback, zoom and mobile layout.')


if __name__=='__main__':check()
