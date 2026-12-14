"""Protocol and UI tests with known synthetic RGB. No model or production port."""
from contextlib import contextmanager
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np
from PIL import Image

from V2.atlas_views import online as o


def fixture(root):
    o.root_init(root)
    (root.parent / "inputs").mkdir()
    for name in ("day", "night", "nuscenes"):
        Image.new("RGB", (112, 64), color=(35, 65, 71)).save(root.parent / "inputs" / (name+".png"))
    other = root / "sources" / "本地场景"
    other.mkdir()
    Image.new("RGB", (64, 64)).save(other / "道路.jpg")
    (other / "文字.txt").write_text("ignore")
    o.write(root / "heartbeat.json", dict(at=time.time(), stage="ready"))


class TestEngine:
    def __init__(self):
        self.calls = []
    def run(self, source, trajectory, mode, seed, out_dir, progress, *,
            history=None, frames=None, forwards=None, decode_calls=None):
        self.calls.append((source, trajectory, mode, seed))
        size = frames or 61
        n = 121 if mode == "dense" else size
        progress(1, n)
        movie = np.zeros((size, 64, 112, 3), dtype=np.uint8)
        movie[..., 0] = np.arange(size)[:, None, None]
        movie[..., 1] = 32 if source == "day" else 70
        np.save(out_dir / "rgb.npy", movie)
        progress(n, n)
        return dict(seconds=dict(wan=0.001, sampler=0.003), history=history or 1, internal=n, synthetic=True)


def arguments(**kw):
    return dict(dict(sources=["day","nuscenes"], trajectory="pan_right", mode="dense", seed=17), **kw)


@contextmanager
def server(root):
    with o.Service(root, 0) as host:
        th = threading.Thread(target=host.serve_forever, daemon=True)
        th.start()
        try:
            yield "http://127.0.0.1:" + str(host.server_port)
        finally:
            host.shutdown()
            th.join()


def request(url, data=None, headers=None):
    extra = {"Content-Type":"application/json"} if data else {}
    req = Request(url, data=json.dumps(data).encode() if data else None, headers={**extra, **(headers or {})})
    return urlopen(req, timeout=4)


class Protocol(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / 'live'
        fixture(self.root)
        self.enterContext(patch.object(o, 'dataset_rows', return_value=[]))

    def test_straight(self):
        for ids in (['day','nuscenes'], ['nuscenes'], [list(o.catalog(self.root))[-1]]):
            with self.assertRaisesRegex(ValueError, 'CAN'):
                o.create_job(self.root, arguments(sources=ids,trajectory='straight'))
        with self.assertRaises(ValueError):
            o.create_job(self.root, arguments(sources=['day'],trajectory='straight',horizon='short'))
        req=o.create_job(self.root, arguments(sources=['day','night'],trajectory='straight',
                                              mode='fast',horizon='short'))
        job=self.root/'jobs'/req['id']
        o.execute(job,TestEngine())
        o.publish_once(self.root)
        for item in o.status(job)['items']:
            self.assertEqual(item['published']['frames'],9)
            self.assertEqual(item['result']['info']['history'],4)

    def test_source_scope(self):
        custom = self.root / 'sources/本地场景/道路.jpg'
        (custom.parent / 'skip.jpg').symlink_to(custom)
        rows = o.catalog(self.root)
        self.assertEqual(len(rows), 4)
        uid = list(rows)[-1]
        h = o.file_hash(custom)
        req = o.create_job(self.root, arguments(sources=[uid]))
        custom.write_bytes(b'changed')
        engine = TestEngine()
        o.execute(self.root / "jobs" / req["id"], engine)
        src = Path(engine.calls[0][0])
        self.assertTrue(src.is_relative_to(self.root / 'jobs'))
        self.assertEqual(o.file_hash(src), h)
        self.assertNotEqual(h, o.file_hash(custom))

    def test_invalid(self):
        for kw in (dict(sources=['day','day']), dict(sources=['../任意']), dict(seed=1.2),
                   dict(seed=True), dict(seed=-1), dict(seed=2**31), dict(trajectory='unknown'),
                   dict(mode='random'), dict(sources=[])):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                o.create_job(self.root, arguments(**kw))
        for value in ('bytes=-0', 'bytes=7-1', 'bytes=6-6,8-9', 'bytes=20-', 'bytes=-'):
            with self.assertRaises(ValueError):
                o.byte_range(value, 10)
        self.assertEqual(o.byte_range('bytes=-3', 10),(7,10))
        self.assertEqual(o.byte_range('bytes=2-200', 10),(2,10))

    def test_serial_restart(self):
        engine = TestEngine()
        job = self.root / 'jobs' / o.create_job(self.root, arguments())['id']
        (job/'0').mkdir()
        (job/'0/unfinished').touch()
        o.execute(job, engine)
        o.execute(job, engine)
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(engine.calls[0],('day','pan_right','dense',17))
        self.assertEqual(engine.calls[1],('nuscenes','pan_right','dense',17))
        rows = o.status(job)['items']
        self.assertTrue(all(v['stage']=='encoding' and v['progress']['done']==121 for v in rows))
        self.assertEqual(len(list(job.glob('interrupted-*/unfinished'))),1)
        o.publish_once(self.root)
        self.assertTrue(o.status(job)['finished'])
        info = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=nb_frames,r_frame_rate','-of','json',str(job/'0/prediction.mp4')])
        stream = json.loads(info)['streams'][0]
        self.assertEqual((stream['nb_frames'], stream['r_frame_rate']),('61','10/1'))

    def test_modes(self):
        engine = TestEngine()
        for mode in ("fast", "fine", "dense"):
            job = self.root / "jobs" / o.create_job(
                self.root, arguments(sources=["night"], mode=mode))["id"]
            o.execute(job, engine)
            row = o.status(job)["items"][0]
            self.assertEqual(row["result"]["info"]["internal"], 121 if mode == "dense" else 61)
            self.assertEqual(engine.calls[-1], ("night", "pan_right", mode, 17))

    def test_failure(self):
        class Missing:
            def run(self,*args,**kwargs):
                np.save(args[-2]/'rgb.npy', np.zeros((60,64,112,3),dtype=np.uint8))
        job = self.root / 'jobs' / o.create_job(self.root, arguments(sources=['day']))['id']
        import contextlib
        with contextlib.redirect_stderr(io.StringIO()):
            o.execute(job,Missing())
        o.publish_once(self.root)
        self.assertEqual(o.status(job)['items'][0]['stage'], 'failed')
        self.assertFalse((job/'0/prediction.mp4').exists())


class Network(Protocol):
    def test_file_entry(self):
        """Double-clicking the HTML must navigate before any API requests."""
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page()
            calls = []
            page.on('request', lambda r: calls.append(r.url))
            # Intercept the navigation. Do not depend on a live GPU or production port.
            page.route('http://127.0.0.1:8782/**',
                       lambda route: route.fulfill(content_type='text/html', body='OK'))
            entry = Path(o.__file__).with_suffix('.html').resolve().as_uri()
            job = '1797092812903178318-959e043ee6'
            for query, expected in [('', ''), ('?job='+job+'&extra=1','?job='+job),
                                    ('?job=invalid','')]:
                page.goto(entry+query, wait_until='commit')
                page.wait_for_url('http://127.0.0.1:8782/'+expected, timeout=5000)
            self.assertFalse(any(url.startswith('file:') and '/api/' in url for url in calls))
            browser.close()

    def test_loopback(self):
        with server(self.root) as url:
            with request(url+'/api/catalog') as resp:
                self.assertEqual(json.load(resp)['worker'],'ready')
            with self.assertRaises(HTTPError) as err:
                request(url+'/api/jobs',arguments(),{'Origin':'http://other.invalid'})
            self.assertEqual(err.exception.code,403)
            with request(url+'/api/jobs',arguments()) as r:
                self.assertEqual(r.status,202)
                jobid = json.load(r)['id']
            job = self.root/'jobs'/jobid
            o.execute(job,TestEngine())
            o.publish_once(self.root)
            prefix = url+'/api/jobs/'+jobid
            with request(prefix+'/0/video.mp4',headers={'Range':'bytes=0-30'}) as r:
                self.assertEqual((r.status,len(r.read())),(206,31))
            with request(prefix+'/0/frames/60.png') as r:
                self.assertEqual(Image.open(io.BytesIO(r.read())).getpixel((0,0)), (60,32,0))
            with self.assertRaises(HTTPError):
                request(prefix+'/0/frames/61.png')
            with self.assertRaises(HTTPError):
                request(prefix+'/0/video.mp4',headers={'Range':'bytes=10000001-'})

    def test_ui(self):
        from playwright.sync_api import sync_playwright
        with server(self.root) as url, sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(viewport={'width':1340,'height':865})
            errors = []
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('requestfailed',lambda r:errors.append(r.url))
            page.goto(url)
            page.wait_for_selector('#sources button')
            page.click('#compare [data-key="multi"]')
            page.click('#modes [data-key="dense"]')
            page.select_option('#trajectory','orbit_right')
            page.fill('#seed','43')
            with page.expect_response('**/api/jobs') as response:
                page.click('#run')
            jobid=response.value.json()['id']
            job=self.root/'jobs'/jobid
            engine=TestEngine()
            o.execute(job,engine)
            o.publish_once(self.root)
            self.assertEqual(engine.calls,[('day','orbit_right','dense',43),('nuscenes','orbit_right','dense',43)])
            page.wait_for_function("document.querySelectorAll('canvas').length===2 && document.querySelector('#play').textContent.includes('暂停')")
            page.click('#play')
            page.locator('.meta summary').first.click()
            self.assertIn('Wan 解码', page.locator('.meta').first.text_content())
            page.locator('#timeline').press('End')
            page.wait_for_function("document.querySelector('#pos').textContent.includes('60 / 60')")
            self.assertEqual(page.evaluate("Array.from(document.querySelectorAll('canvas'),c=>Array.from(c.getContext('2d').getImageData(0,0,1,1).data))"),[[60,32,0,255],[60,70,0,255]])
            page.click('#prev')
            page.wait_for_function("document.querySelector('#pos').textContent.includes('59 / 60')")
            page.click('#next')
            for width in (1440,860,390):
                page.set_viewport_size(dict(width=width,height=850))
                self.assertTrue(page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
            page.click('#compare [data-key="one"]')
            page.click('#modes [data-key="fine"]')
            page.click('#sources [data-id="night"]')
            page.wait_for_selector('#cards.single article')
            self.assertEqual(page.locator('#cards article').count(),1)
            self.assertEqual(page.locator('#transport').is_visible(),False)
            page.select_option('#history',jobid)
            page.wait_for_function("document.querySelectorAll('canvas').length===2")
            self.assertEqual(page.locator('#seed').input_value(),'43')
            self.assertEqual(errors,[])
            print('Chromium',browser.version,'two synchronized lossless views and 390/860/1440px layouts passed')
            browser.close()


if __name__=="__main__":
    tests=unittest.TestSuite()
    tests.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(Protocol))
    if '--browser' in sys.argv:
        tests.addTests(Network(k) for k in ('test_file_entry','test_loopback','test_ui'))
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful())
