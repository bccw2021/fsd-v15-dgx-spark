"""Local Chromium checks. Nothing is sent to an online server."""
from playwright.sync_api import sync_playwright
from .report import RUN, completed_arms


def check(root=RUN, *, fixture=False):
    arms = completed_arms(root)
    count = 3 + len(arms)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu"])
        tab = browser.new_page(viewport={"width":1320,"height":930})
        errors = []
        tab.on("pageerror",lambda e:errors.append(str(e)))
        tab.on("requestfailed",lambda r:errors.append(r.url))
        tab.set_default_timeout(6000)
        tab.goto((root/"report.html").as_uri())

        def ready():
            tab.wait_for_selector("#status[data-state=ready]")
            tab.wait_for_function("Array.from(document.images).every(x=>x.complete&&x.naturalWidth===448)")
            all_ids = tab.locator("#cards img,#footprint img").evaluate_all("els=>els.map(el=>el.dataset.frame)")
            assert len(set(all_ids))==1 and len(all_ids)==2*count
            assert not errors,errors

        ready()
        assert tab.locator("#test").is_visible()==fixture
        assert tab.locator("#clip").input_value()=="curve-01"
        assert tab.locator("#arm").input_value()==arms[-1]
        assert tab.locator("#group").input_value()=="curves"
        print(tab.locator("#status").inner_text(),tab.locator("#borderNumbers").inner_text())
        shortcuts = ["mask/aligned","search/mask","tuned/search","tuned/aligned"]
        if "sensor" in arms:
            shortcuts += ["sensor/tuned","sensor/aligned"]
            assert tab.locator("#supplement").is_visible() and tab.locator("#criteria .extra").count()==2
        else:
            assert not tab.locator("#supplement").is_visible()
        for pair in shortcuts:
            tab.locator('[data-pair="'+pair+'"]').click()
            ready()
            assert [tab.locator("#"+tag).input_value() for tag in ("arm","ref")]==pair.split("/")
            for frame in (1,4,8):
                tab.locator("#strip button").nth(frame-1).click()
                ready()
                assert tab.locator("#observed img").first.get_attribute("data-frame")=="curve-01-"+str(frame)
                assert tab.locator("#primary img").first.get_attribute("src").endswith(pair.split("/")[0]+"-"+str(frame)+".png")
        tab.locator("#edge").check()
        tab.select_option("#zoom","2")
        assert tab.locator("img.overlay:visible").count()==count
        for i,name in enumerate(arms):
            assert tab.locator("#footprint img.overlay").nth(i).get_attribute("src").endswith("zone-"+name+"-8.png")
        assert tab.locator("#primary img.overlay").get_attribute("src").endswith("zone-"+arms[-1]+"-8.png")
        tab.locator("#reset").click()
        tab.locator("#edge").uncheck()
        assert tab.locator("img.overlay:visible").count()==0
        tab.locator("#play").click()
        tab.wait_for_selector('#observed img[data-frame="curve-01-1"]')
        tab.locator("#play").click()
        for g in ("original","curves","all"):
            tab.select_option("#group",g)
            ready()
            if not fixture:
                assert tab.locator("#clip option").count()==dict(all=47,original=23,curves=24)[g]
        for ref in ("memory","I","V3","repeat","aligned"):
            tab.select_option("#ref",ref)
            ready()
        for key in tab.locator("#clip option").evaluate_all("opts=>opts.map(x=>x.value)"):
            tab.select_option("#clip",key)
            ready()
        for w in (360,760,1320):
            tab.set_viewport_size(dict(width=w,height=900))
            ready()
            assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth"),w
        print(len(shortcuts),"shortcuts, 3 frames, playback, source overlays, all windows, 3 viewports. Errors", errors)
        browser.close()


if __name__=="__main__":
    check()
