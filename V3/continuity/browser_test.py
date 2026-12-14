"""Check regenerated local pages with the host's existing Chromium. No server is started."""
import argparse
from playwright.sync_api import sync_playwright
from V3.evaluate import ROOT,require,read


def check(arm, viewer=None):
    folder=ROOT/'runs/v3-continuity-20261214'/arm
    cases=read(folder/'metrics.json')['keys']
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=['--disable-gpu'])
        p=browser.new_page(viewport=dict(width=1420,height=1000))
        p.on('pageerror',lambda exc:errors.append(str(exc)))
        p.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        p.set_default_timeout(8000)
        p.goto(((viewer or (folder/'viewer'))/'index.html').as_uri())
        def ready():
            p.wait_for_selector('#status[data-state=ready]')
            assert p.locator('#tiles article').count()==4 and p.locator('#tiles canvas').count()==8
        ready()
        assert p.locator('#case').input_value()=='curve-01' and '+0.8' in p.locator('#clock').inner_text()
        assert p.locator('#past canvas').count()==4
        assert p.locator('#track').input_value()=='curve-01/02'
        assert '原帧 388' in p.locator('#past figcaption').nth(2).inner_text()
        assert '无关联' in p.locator('#past figcaption').nth(0).inner_text()
        if arm=='rotate':
            assert '只供复核' in p.locator('#idNote').inner_text()
        p.locator('#track').select_option('curve-01/01')
        assert all('curve-01/01' in text for text in p.locator('#past figcaption').all_inner_texts())
        assert p.locator('#pairs tbody tr').count()==2
        assert p.locator('#timing tbody tr').count()==4
        assert p.locator('#checks tbody tr').count()==3
        p.locator('#boxes').check()
        for frame in range(7,0,-1):
            p.locator('#back').click()
            ready()
            assert '+0.'+str(frame) in p.locator('#clock').inner_text()
        p.locator('#group').select_option('all')
        ready()
        assert p.locator('#case option').count()==47
        for case in cases:
            p.locator('#case').select_option(case)
            ready()
            assert case in p.locator('#place').inner_text()
            assert p.locator('#past').get_attribute('data-key')==case
            if case=='curve-09':
                assert p.locator('#track').is_disabled()
                assert p.locator('#segment').is_disabled()
            if case=='curve-05':
                p.locator('#segment').select_option(index=0)
                assert p.locator('#chain button').count()==8
                p.locator('#chain button:enabled').first.click()
                ready()
                assert p.locator('#chain button[aria-current=true]').count()==1
        for width in [370,768,1200,1620]:
            p.set_viewport_size(dict(width=width,height=820))
            require(p.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),'horizontal overflow')
        for scope in ('large_right','all','original','curves','right'):
            p.locator('#scope').select_option(scope)
            assert p.locator('#scores tr').count()>=4
        for b in p.locator('#examples button').all():
            b.click()
            ready()
        assert p.locator('#examples button').count()>=2
        p.locator('#play').click()
        p.wait_for_timeout(800)
        p.locator('#play').click()
        ready()
        browser.close()
    require(not errors,errors)
    print(arm,'47 cases, 8 frames, 5 groups, ID history, continuity, playback, vehicle boxes, failure buttons and viewport sizes verified')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm')
    check(parser.parse_args().arm)
