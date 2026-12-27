"""Run headless Chromium against the local export without an HTTP server or GPU."""
import argparse

from playwright.sync_api import sync_playwright
from V3.evaluate import read, require
from .viewer import RUN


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
        require(get("#case").input_value() == "curve-05" and "+0.8" in get("#clock").inner_text(), "start")
        require(get("#case option").count() == len(cases) == 47, "incomplete case list")
        require(get("#timeline .late").count() == 4, "wrong horizon")
        require("daylight" in get("#tiles").inner_text() and arm in get("#tiles").inner_text(), "model names")
        require("42.86%" in get("#kpi").inner_text() and "43.33%" in get("#kpi").inner_text(), "wrong denominator")
        require("4 / 14" in get("#strict tbody tr").first.inner_text(), "strict overlap")
        require("16 / 37" in get("#focusStats").inner_text() and get("#links a").count() == 6, "frozen links")
        require(get("#atFrame button").count() == 6, "real vehicle count")
        get("#atFrame button").first.click()
        require(get('#atFrame [aria-pressed="true"]').count() == 1 and
                get("#tiles .detail:visible").count() == 3, "vehicle zoom")
        get("#atFrame button").first.click()
        require(get("#tiles .detail:visible").count() == 0, "turn vehicle zoom off")
        require(get("#partialCases button").count() == 6 and "1 / 6" in get("#partialTotals").inner_text()
                and "4 / 6" in get("#partialTotals").inner_text(), "partial review denominator")
        for code, key, t in [("B","curve-05",8), ("C","curve-05",8), ("E","curve-05",6),
                             ("M","curve-07",8), ("K","curve-07",7)]:
            get(f"#shortcuts [data-code={code}]").click()
            ready()
            require(get("#case").input_value() == key and f"+0.{t}" in get("#clock").inner_text()
                    and code in get("#reviewNote").inner_text() and "交并比" in get("#auditFocus").inner_text()
                    and get("#tiles .detail:visible").count() == 3, code)
        for b in get("#partialCases button").all():
            b.click()
            ready()
            require("疑似局部遮挡" in get("#reviewNote").inner_text()
                    and "交并比" in get("#auditFocus").inner_text(), "partial case")
        get("#clearReview").click()
        require(not get("#auditFocus").inner_text(), "stale audit")
        get("#timeline button").last.click()
        ready()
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
                    and get("#metrics tbody tr").count() == 6 and get("#strict tbody tr").count() == 4, name)
        for button in get("#events button").all():
            button.click()
            ready()
        require(get("#events button").count() >= 3, "failure examples")
        get("details summary").click()
        require(get("#review tbody tr").count() == 13, "review cohort")
        get("#review button").first.click()
        ready()
        require(get("#case").input_value() == "curve-05" and "红色厢车" in get("#reviewNote").inner_text()
                and get("#tiles .detail:visible").count() == 3 and not get("#boxes").is_checked(),
                "manual review")
        get("#timeline button").nth(2).click()
        ready()
        require("无目视标记" in get("#reviewNote").inner_text()
                and get("#tiles .detail:visible").count() == 0, "stale visual annotation")
        get("#clearReview").click()
        require(not get("#reviewFocus").is_visible() and get("#boxes").is_checked(), "review reset")
        get("#play").click()
        page.wait_for_timeout(770)
        get("#play").click()
        ready()
        for width in (360, 740, 810, 1200, 1600):
            page.set_viewport_size(dict(width=width, height=830))
            require(page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), f"overflow {width}")
        browser.close()
    require(not errors, errors)
    print(arm, "47 windows, 8 time points, 4 overlays, 5 cohorts, zoom, segments, 6 partial cases and playback verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    check(parser.parse_args().arm)
