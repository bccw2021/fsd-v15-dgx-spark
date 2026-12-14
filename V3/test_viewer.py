"""Check real local HTML in Chromium, or use labelled V2 controls in a temporary folder."""
import argparse
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from .viewer import I, JOINT, build, digest, pixels, read


def controls(root, keys=("curve-01", "curve-04", "tr2", "x02349b157c70d92e-000")):
    for key in keys:
        path = root / key
        path.mkdir(parents=True)
        original = I / "cases" / key
        shutil.copyfile(original / "driver.json", path / "driver.json")
        anchor = pixels(JOINT / "truth" / (key + ".npy"))[0]
        clip = pixels(original / "rgb.npy")
        np.save(path / "input.npy", anchor)
        np.save(path / "rgb.npy", clip)
        meta = dict(key=key, seed=17, seconds=read(original / "result.json")["seconds"],
                    input_sha256=digest(anchor), rgb_sha256=digest(clip), viewer_test_copy=True)
        (path / "result.json").write_text(json.dumps(meta), encoding="utf-8")


def browser_check(html, keys, *, fixture=False):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.set_default_timeout(8000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(html.resolve().as_uri() + f"#case={keys[-1]}&t=5")

        def frame(key, i):
            page.wait_for_function("""id => document.querySelector('#status').dataset.state === 'ready'
              && [...document.querySelectorAll('.full canvas')].filter(c => c.dataset.frame === id).length === 5""",
                                   arg=f"{key}-{i}")
            assert page.locator("#clip").input_value() == key
            assert page.locator('#strip [aria-pressed=true]').inner_text() == f"+{i/10:.1f} 秒"
            assert page.url.endswith(f"#case={key}&t={i}")

        frame(keys[-1], 5)
        assert page.locator("#warning").is_visible() == fixture
        assert ("未测" in page.locator("#timing").inner_text()) == fixture
        assert page.locator("#clip option").count() == len(keys)
        page.locator("#after").click()
        frame(keys[0], 5)
        page.locator("#next").click()
        frame(keys[0], 6)
        page.keyboard.press("ArrowLeft")
        frame(keys[0], 5)
        page.locator("#strip button").last.click()
        frame(keys[0], 8)
        page.locator(".full").nth(1).click(position={"x": 2, "y": 2})
        page.locator("#zoom").select_option("8")
        assert "(0, 0)" in page.locator("#focus").inner_text()
        assert "56 × 32" in page.locator("#focus").inner_text()
        assert len(set(page.locator(".full i").evaluate_all("xs => xs.map(x => x.style.cssText)"))) == 1
        page.locator("#box").uncheck()
        assert page.locator(".full i").first.is_hidden()
        page.locator("#box").check()
        page.locator("#center").click()
        assert "(196, 112)" in page.locator("#focus").inner_text()
        for count in [2, 3, 5]:
            page.locator("#view").select_option(str(count))
            assert page.locator("article:visible").count() == count
            assert page.locator('[data-arm="V3"]').is_visible()
            assert page.locator('[data-arm="real"]').is_visible()
        page.locator("#rate").select_option("200")
        page.locator("#play").click()
        page.wait_for_selector('#strip button:nth-child(2)[aria-pressed=true]')
        page.locator("#play").click()
        assert page.locator("#play").inner_text() == "播放"
        page.evaluate("() => { change(-1); seek(3); change(1); seek(6); seek(1); }")
        frame(keys[0], 1)
        for width in (1440, 1150, 960, 720, 390, 320):
            page.set_viewport_size({"width": width, "height": 900})
            assert page.evaluate("document.documentElement.scrollWidth") <= width, width
        page.evaluate("""async () => {
          for (let j = 0; j < cases.length; j++) {
            for (let i = 1; i <= 8; i++) {
              await load(j, i);
              const id = cases[j].key + "-" + i;
              if (statusLine.dataset.state !== "ready" ||
                  [...document.querySelectorAll(".full canvas")].some(c => c.dataset.frame !== id))
                throw Error(id);
            }
          }
        }""")
        frame(keys[-1], 8)
        assert not errors, errors
        if fixture:
            # A missing image must never leave a partial or stale set on display.
            (html.parent / "viewer-images" / keys[0] / "V3-2.png").unlink()
            page = browser.new_page()
            page.goto(html.resolve().as_uri() + f"#case={keys[0]}&t=2")
            page.wait_for_selector('#status[data-state="error"]')
            assert page.locator("#cards").is_hidden()
            page.locator("#next").click()
            page.wait_for_selector('#status[data-state="ready"]')
        browser.close()
        print(f"Chromium · {len(keys)*8} complete frame sets · seek, play, zoom, 320–1440 px OK")


@unittest.skipUnless((I / "gpu.json").is_file(), "Requires local V2 replay archives")
class ViewerTests(unittest.TestCase):
    def test_export(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "replay"
            controls(root, keys=("curve-04",))
            html = build(root)
            build(root, check=True)
            folder = html.parent / "viewer-images/curve-04"
            self.assertEqual(len(list(folder.glob("*.png"))), 40)
            truth = pixels(JOINT / "truth/curve-04.npy")
            source = pixels(root / "curve-04/rgb.npy")
            self.assertFalse(np.array_equal(source[0], truth[0]))
            for i in (1, 8):
                for name, expected in (("real", truth[i]), ("V3", source[i]), ("repeat", truth[0])):
                    with Image.open(folder / f"{name}-{i}.png") as image:
                        np.testing.assert_array_equal(np.asarray(image), expected)
                delta = np.abs(source[i].astype(float) - truth[i]).mean(axis=-1)
                with Image.open(folder / f"heat-{i}.png") as image:
                    heat = np.asarray(image)
                    np.testing.assert_array_equal(heat[delta >= 64][0], [255, 221, 114])
                    np.testing.assert_array_equal(heat[delta == 0][0], [13, 23, 40])
            shutil.copyfile(folder / "real-1.png", folder / "V3-1.png")
            with self.assertRaisesRegex(ValueError, "image mismatch"):
                build(root, check=True)
            path = root / "curve-04/result.json"
            meta = read(path)
            del meta["viewer_test_copy"]
            path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unmarked"):
                build(root)

    @unittest.skipUnless(find_spec("playwright"), "Requires Playwright and Chromium")
    def test_browser(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "replay"
            controls(root)
            browser_check(build(root), sorted(p.name for p in root.iterdir() if (p/"result.json").exists()), fixture=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", nargs="?", type=Path, help="Verify an existing V3 export read-only")
    args = parser.parse_args()
    if args.replay is None:
        unittest.main(argv=[__file__])
    else:
        from .evaluate import snapshot
        browser_check(build(args.replay, check=True), sorted(snapshot(args.replay)))
