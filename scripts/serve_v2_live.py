"""Serve the V2 worker's read-only camera/forecast views and local replay controls."""
import argparse
import json
from pathlib import Path
import re
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit

from serve_miniworld_online import Handler, MAX_CONTROL_BYTES, atomic_control, read_record

PAGE = Path(__file__).with_name('v2_live.html')
MEDIA = re.compile(r'/(?:live/[0-9]+|items/[0-9]+-(?:day|night)-[0-9]+-[0-9]+/(?:prediction|anchor|truth-[1-8]))\.jpg')


class Viewer(Handler):
    def log_message(self, fmt, *args):
        # Camera polling is frequent. Keep diagnostics and control changes.
        if str(args[1]) != '200' or self.command == 'POST':
            super().log_message(fmt, *args)

    def _get(self, head=False):
        if not self._trusted_request():
            return self._json(403, {'error':'Local origin required'})
        path = urlsplit(self.path).path
        if path == '/':
            return self._reply(200, PAGE.read_bytes(), 'text/html; charset=utf-8', head)
        if path == '/favicon.ico':
            return self._reply(204, b'', head=head)
        if path == '/api/state':
            state, stamp, error = read_record(self.server.run/'state.json')
            if not state:
                state = dict(status='error' if error else 'loading', message=error or '等待 V2 推理进程', latest=None, live=None)
            elif stamp and time.time()-stamp > 6:
                state.update(status='error', message='推理进程已停止更新，画面为最后一次记录')
            return self._reply(200, json.dumps(state, ensure_ascii=False).encode(), head=head)
        if MEDIA.fullmatch(path):
            item = self.server.run / path[1:]
            try:
                if not item.resolve().is_relative_to(self.server.run):
                    return self._json(403, {'error':'Invalid media path'})
                return self._reply(200, item.read_bytes(), 'image/jpeg', head)
            except FileNotFoundError:
                return self._json(404, {'error':'画面已移出滚动缓存'})
        return self._json(404, {'error':'Not found'})

    def do_POST(self):
        if not self._trusted_request():
            return self._json(403, {'error':'Local origin required'})
        if urlsplit(self.path).path != '/api/control':
            return self._json(404, {'error':'Not found'})
        if self.headers.get_content_type() != 'application/json' or self.headers.get('Transfer-Encoding'):
            return self._json(415, {'error':'Expected a JSON replay command'})
        try:
            size = int(self.headers.get('Content-Length',''))
            if not 0 < size <= MAX_CONTROL_BYTES:
                raise ValueError
            cmd = json.loads(self.rfile.read(size))
            if not isinstance(cmd, dict) or set(cmd) != {'clip'} or cmd['clip'] not in ('day','night'):
                raise ValueError
        except (ValueError, UnicodeError):
            return self._json(400, {'error':'Choose day or night'})
        with self.server.control_lock:
            prev, _, err = read_record(self.server.run/'control.json')
            if err:
                return self._json(503, {'error':err})
            record = dict(clip=cmd['clip'], revision=prev.get('revision',0)+1)
            atomic_control(self.server.run, record)
        return self._json(202, record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--port', type=int, default=8780)
    args = p.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port), Viewer) as server:
        server.run = args.run.resolve(strict=True)
        server.control_lock = threading.Lock()
        print(f'V2 live http://127.0.0.1:{args.port}/ ({server.run})', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
