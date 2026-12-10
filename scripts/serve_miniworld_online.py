"""Loopback-only UI/control transport for the separate online inference worker.

This service never loads a model or starts/stops the worker. A successful POST
means its command was atomically queued; worker status alone indicates applied
state. Container PIDs are not probed as host processes.
"""
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from urllib.parse import unquote, urlsplit

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_RUN=ROOT/'runs/miniworld-online-20261208'
UI=Path(__file__).with_name('miniworld_online_ui.html')
ACTIONS={'resume','pause','restart','select'}
CLIPS={'day','night'}
MAX_CONTROL_BYTES=4096
MAX_STATUS_BYTES=2*1024*1024
IMAGE_TYPES={'.jpg':'image/jpeg','.jpeg':'image/jpeg','.png':'image/png',
    '.webp':'image/webp','.gif':'image/gif','.avif':'image/avif'}


def read_record(path):
    try:
        with path.open('rb') as source:
            stat=os.fstat(source.fileno());raw=source.read(MAX_STATUS_BYTES+1)
        if len(raw)>MAX_STATUS_BYTES:raise ValueError('Record too large')
        value=json.loads(raw)
        if not isinstance(value,dict):raise ValueError('Record must be an object')
        # Python's decoder accepts NaN/Infinity; browsers' JSON parsers do not.
        json.dumps(value,allow_nan=False)
        return value,stat.st_mtime,None
    except FileNotFoundError:return {},None,None
    except (OSError,ValueError):return {},None,'暂时无法读取 '+path.name


def status_snapshot(run,now=None):
    now=time.time() if now is None else now
    status,sm,se=read_record(run/'status.json')
    latest,lm,le=read_record(run/'latest.json')
    capture,cm,ce=read_record(run/'capture.json')
    age=lambda stamp:None if stamp is None else max(0.,now-stamp)
    status_age=age(sm)
    # A fresh file is heartbeat evidence, not proof of an arbitrary process ID.
    health={'server_time_unix':now,'status_age_seconds':status_age,
        'latest_age_seconds':age(lm),'capture_age_seconds':age(cm),
        'heartbeat_recent':status_age is not None and status_age<=3.,
        'heartbeat_threshold_seconds':3.,'process_alive':None,
        'process_alive_basis':'Container PID not probed on host; file heartbeat only',
        'read_errors':[error for error in (se,le,ce) if error]}
    return {'status':status,'latest':latest,'capture':capture,'health':health}


def validate_control(value):
    if not isinstance(value,dict) or set(value)!={'action','clip','nonce'}:
        raise ValueError('Expected action, clip and nonce only')
    if not isinstance(value['action'],str) or value['action'] not in ACTIONS:
        raise ValueError('Unknown control action')
    if not isinstance(value['clip'],str) or value['clip'] not in CLIPS:
        raise ValueError('Unknown clip')
    nonce=value['nonce']
    if (not isinstance(nonce,str) or not 1<=len(nonce)<=128
            or any(not (c.isascii() and (c.isalnum() or c in '-_.:')) for c in nonce)):
        raise ValueError('Invalid unique nonce')
    return {key:value[key] for key in ('action','clip','nonce')}


def atomic_control(run,value):
    run.mkdir(parents=True,exist_ok=True)
    name=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=run,
                prefix='.control-',suffix='.tmp',delete=False) as output:
            name=output.name;json.dump(value,output,ensure_ascii=False)
            output.write('\n');output.flush();os.fsync(output.fileno())
        os.replace(name,run/'control.json');name=None
    finally:
        if name is not None:
            try:os.unlink(name)
            except FileNotFoundError:pass


class OnlineServer(ThreadingHTTPServer):
    daemon_threads=True
    allow_reuse_address=True
    def __init__(self,address,run):
        if address[0]!='127.0.0.1':raise ValueError('Loopback binding required')
        self.run=Path(run).resolve();self.control_lock=threading.Lock()
        self.nonces=deque(maxlen=1024)
        super().__init__(address,Handler)


class Handler(BaseHTTPRequestHandler):
    server:OnlineServer

    def _trusted_request(self):
        port=self.server.server_port
        hosts={f'127.0.0.1:{port}',f'localhost:{port}'}
        if self.headers.get('Host') not in hosts:return False
        origin=self.headers.get('Origin')
        return origin is None or origin in {'http://'+host for host in hosts}

    def _reply(self,code,body,kind='application/json; charset=utf-8',head=False):
        self.send_response(code);self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        if not head:
            try:self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):pass

    def _json(self,code,value):
        self._reply(code,json.dumps(value,ensure_ascii=False,allow_nan=False).encode())

    def do_HEAD(self):self._get(head=True)
    def do_GET(self):self._get(head=False)

    def _get(self,head=False):
        if not self._trusted_request():return self._json(403,{'error':'Local origin required'})
        path=unquote(urlsplit(self.path).path)
        if path=='/':return self._reply(200,UI.read_bytes(),'text/html; charset=utf-8',head)
        if path=='/api/status':
            body=json.dumps(status_snapshot(self.server.run),ensure_ascii=False,allow_nan=False).encode()
            return self._reply(200,body,head=head)
        if path.startswith('/public/'):
            relative=path[len('/public/'):]
            parts=relative.split('/')
            if not relative or any(p in ('','.','..') for p in parts) or '\\' in relative or '\x00' in relative:
                return self._json(403,{'error':'Invalid public image path'})
            public=self.server.run/'public';candidate=public/relative
            if candidate.suffix.lower() not in IMAGE_TYPES:return self._json(404,{'error':'Image not found'})
            try:
                public=public.resolve(strict=True);resolved=candidate.resolve(strict=True)
                if not resolved.is_relative_to(public) or not resolved.is_file():
                    return self._json(403,{'error':'Image outside public directory'})
                # Reject symlinks even if they currently resolve inside public.
                if any(p.is_symlink() for p in (candidate,*candidate.parents)
                       if p==self.server.run/'public' or p.is_relative_to(self.server.run/'public')):
                    return self._json(403,{'error':'Public symlinks are not served'})
                with resolved.open('rb') as source:body=source.read()
                return self._reply(200,body,IMAGE_TYPES[candidate.suffix.lower()],head)
            except (OSError,ValueError):return self._json(404,{'error':'Image not found'})
        return self._json(404,{'error':'Not found'})

    def do_POST(self):
        if not self._trusted_request():return self._json(403,{'error':'Local origin required'})
        if urlsplit(self.path).path!='/api/control':return self._json(404,{'error':'Not found'})
        if self.headers.get('Content-Type','').split(';')[0].strip().lower()!='application/json':
            return self._json(415,{'error':'application/json required'})
        try:length=int(self.headers.get('Content-Length',''))
        except ValueError:return self._json(411,{'error':'Content-Length required'})
        if not 0<length<=MAX_CONTROL_BYTES:return self._json(413,{'error':'Control payload too large or empty'})
        if self.headers.get('Transfer-Encoding'):return self._json(400,{'error':'Transfer encoding unsupported'})
        try:value=validate_control(json.loads(self.rfile.read(length)))
        except (ValueError,UnicodeError):return self._json(400,{'error':'Invalid control payload'})
        with self.server.control_lock:
            previous,_,_=read_record(self.server.run/'control.json')
            if value['nonce'] in self.server.nonces or previous.get('nonce')==value['nonce']:
                return self._json(409,{'error':'Control nonce already used'})
            try:atomic_control(self.server.run,value)
            except OSError:return self._json(500,{'error':'Could not queue control'})
            self.server.nonces.append(value['nonce'])
        self._json(202,{'accepted':True,'applied':False,'control':value})


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--run',type=Path,default=DEFAULT_RUN)
    args=parser.parse_args();server=OnlineServer(('127.0.0.1',8780),args.run)
    print(json.dumps({'url':'http://127.0.0.1:8780','run':str(server.run),'worker_started':False}),flush=True)
    try:server.serve_forever(poll_interval=.5)
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
