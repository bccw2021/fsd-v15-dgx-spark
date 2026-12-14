"""Run headless Chromium against the local export without an HTTP server or GPU."""
import argparse

from playwright.sync_api import sync_playwright
from V3.evaluate import read, require
from .viewer import RUN, REFERENCE


def check(arm, viewer=None, trial_root=RUN):
    viewer = viewer or RUN/arm/"viewer"
    cases = read(trial_root/arm/"metrics.json")["keys"]
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1400, "height": 1050})
        page.set_default_timeout(9000)
        page.on("pageerror", lambda exc:errors.append(str(exc)))
        page.on("console", lambda msg:errors.append(msg.text) if msg.type == "error" else None)
        page.on("request", lambda req:errors.append(req.url) if not req.url.startswith("file:") else None)
        page.goto((viewer/"index.html").as_uri())
        get = page.locator

        def ready():
            page.wait_for_selector("#status[data-state=ready]")
            require(get("#tiles .full").count() == 3 and get("#tiles .detail").count() == 3, "view count")

        ready()
        require(get("#case").input_value() == "curve-07" and "+0.8" in get("#clock").inner_text(), "start")
        require(get("#case option").count() == len(cases) == 47, "incomplete case list")
        require(get("#timeline .late").count() == 4, "wrong horizon")
        get("#boxes").uncheck()
        masks = set()
        for mode in ("none", "outside", "void", "both"):
            get("#layer").select_option(mode)
            masks.add(get("#full-truth").screenshot())
        require(len(masks) == 4, "masks indistinguishable")
        get("#layer").select_option("none")
        get("#boxes").check()
        get("#full-trial").click()
        require(get("#zoom").is_checked() and get("#tiles .detail:visible").count() == 3, "zoom")
        get("#zoom").uncheck()
        for i in range(8):
            get("#timeline button").nth(i).click()
            ready()
            require(f"+0.{i+1}" in get("#clock").inner_text(), "time selection")
        get("#segment").select_option(index=1)
        get("#trackGrid button").nth(4).click()
        ready()
        require("+0.5" in get("#clock").inner_text(), "segment navigation")
        for key in cases:
            get("#case").select_option(key)
            ready()
            require(key in get("#place").inner_text(), key)
            if key == "curve-09":
                require(get("#segment").is_disabled(), "no observed segments expected")
        for name, count in (("large_right", 5), ("curves", 24), ("original", 23), ("right", 12), ("all", 47)):
            get("#group").select_option(name)
            ready()
            get("#scope").select_option(name)
            require(get("#case option").count() == count and get("#plots svg").count() == 2
                    and get("#metrics tbody tr").count() == 6, name)
        for button in get("#events button").all():
            button.click()
            ready()
        require(get("#events button").count() >= 3, "failure examples")
        get("#play").click()
        page.wait_for_timeout(770)
        get("#play").click()
        ready()
        for width in (360, 740, 810, 1200, 1600):
            page.set_viewport_size(dict(width=width, height=830))
            require(page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), f"overflow {width}")
        browser.close()
    require(not errors, errors)
    print(arm, "47 windows, 8 time points, 4 overlays, 5 cohorts, zoom, segments and playback verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    check(parser.parse_args().arm)
