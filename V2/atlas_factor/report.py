"""Assemble a file:// report. The numeric sources are frozen next to the page."""
from pathlib import Path
import argparse
import json
from .assessment import OUT, read, NAMES, PATHS, TEST, sha, results
from V2.atlas_views.make_video import probe


def build():
    summary=read(OUT/'assessment.json')
    assert results()==summary
    inputs=read(OUT/'inputs/manifest.json')
    val=read(OUT/'validation-wide.json')
    media=read(OUT/'clips/manifest.json')
    log=read(OUT/'training/log.json')
    for key in TEST:
        video=OUT/'clips'/(key+'.mp4')
        assert media[key]['sha']==sha(video) and probe(video)==media[key]['info']
        assert all((OUT/'clips'/f'{key}-{i}.png').exists() for i in (8,24,60))
    early={}
    for file in ('wide.json','wide-reverse.json'):
        for key,group in read(OUT/file).items():
            early[key]={a:[v['all']['overlap']['mae'],v['all']['new']['mae']] for a,v in group.items()}
    slim={k:{a:[[v['new']['mae'],v['overlap']['mae'],v['new']['edge_mae']] for v in val[k][a]['rows']]
             for a in NAMES} for k in TEST}
    data=dict(names=NAMES,paths=PATHS,loss=[[r[k] for r in log] for k in ('loss','seen','new')],
              scores=slim,first=early,dates={r['key']:r['day'] for r in inputs['rows']},**summary)
    return Path(__file__).with_name('report.html').read_text().replace('__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False))


def check_web():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b=pw.chromium.launch(headless=True)
        p=b.new_page(viewport=dict(width=1440,height=940))
        errors=[]
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.on('requestfailed',lambda r:errors.append(r.url))
        p.goto((OUT/'report.html').as_uri())
        assert p.locator('#summary tr').count()==3
        for j,k in enumerate(TEST):
            p.locator('#cases button').nth(j).click()
            for i in (8,24,60):
                p.locator(f'button[data-i="{i}"]').click()
                p.wait_for_function('(s)=>{const x=document.querySelector("#frame");return x.complete && x.naturalWidth===932 && x.src.endsWith(s)}',arg=f'{k}-{i}.png')
                assert p.locator('#clip').get_attribute('href')==f'clips/{k}.mp4'
            assert p.locator('#single tr').count()==3 and p.locator('svg polyline').count()>=12
        for w in (390,1440):
            p.set_viewport_size(dict(width=w,height=900))
            assert p.evaluate('document.documentElement.scrollWidth<=innerWidth')
        for link in p.locator('a[href]').all():
            v=link.get_attribute('href')
            if not v.startswith(('#','http')):assert (OUT/v).is_file(),v
        assert not errors,errors
        print('Chromium',b.version,'4 cases, 12 synchronized panels, charts, local links, mobile and desktop OK')
        b.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--browser',action='store_true')
    args=parser.parse_args()
    html=build()
    if args.check:assert (OUT/'report.html').read_text()==html
    else:(OUT/'report.html').write_text(html)
    if args.browser:check_web()
