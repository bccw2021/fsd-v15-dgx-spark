"""Exercise the local report with Chromium. This task never calls the online server."""
from playwright.sync_api import sync_playwright
from .paths import RUN


def check():
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu"])
        tab = browser.new_page(viewport={"width":1320,"height":930})
        errors=[]
        tab.on("pageerror", lambda e:errors.append(str(e)))
        tab.on("requestfailed",lambda r:errors.append(r.url))
        tab.set_default_timeout(4500)
        tab.goto((RUN/'report.html').as_uri())

        def ready():
            tab.wait_for_selector('#status[data-state=ready]')
            tab.wait_for_function('Array.from(document.images).every(x=>x.complete&&x.naturalWidth>0)')
            assert len(set(tab.locator('#cards img').evaluate_all('els=>els.map(el=>el.dataset.frame)')))==1

        ready()
        assert tab.locator('#clip').input_value()=='curve-04'
        assert tab.locator('#arm').input_value()=='aligned'
        assert tab.locator('#group').input_value()=='curves'
        print(tab.locator('#status').inner_text(),tab.locator('#borderNumbers').inner_text())
        for pair in ('meanflow/V3','memory/aligned','fast/memory','basefast/V3','aligned/V3'):
            tab.locator('[data-pair="'+pair+'"]').click()
            ready()
            assert [tab.locator('#'+tag).input_value() for tag in ('arm','ref')]==pair.split('/')
            for frame in (1,4,8):
                tab.locator('#strip button').nth(frame-1).click()
                ready()
                assert tab.locator('#observed img').get_attribute('data-frame')=='curve-04-'+str(frame)
        tab.locator('#edge').check()
        tab.select_option('#zoom','2')
        tab.locator('#reset').click()
        tab.locator('#edge').uncheck()
        tab.locator('#play').click()
        tab.wait_for_selector('#observed img[data-frame="curve-04-1"]')
        tab.locator('#play').click()
        for i in range(24):
            tab.select_option('#borderKey',f'curve-{i:02d}')
            ready()
            assert tab.locator('#footprint img').first.get_attribute('src')==f'padding/curve-{i:02d}/condition.png'
        tab.select_option('#group','all')
        assert tab.locator('#clip option').count()==47
        for w in (360, 760, 1320):
            tab.set_viewport_size(dict(width=w,height=900))
            ready()
            assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth"),w
        print('5 pairs, 3 frames, autoplay, 24 source masks, 47 choices, 3 viewports. Errors',errors)
        assert not errors
        browser.close()

if __name__=='__main__':
    check()
