"""Loopback-only verified dashboard for an independent inference/evaluation worker.

This service never loads a model or starts/stops the worker. A successful POST
means its command was atomically queued; worker status alone indicates applied
state. Container PIDs are not probed as host processes.
"""
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_RUN=ROOT/'runs/miniworld-verified-online-20261208'
UI=Path(__file__).with_name('miniworld_verified_ui.html')
ACTIONS={'resume','pause','restart','select'}
CLIPS={'day','night'}
MAX_CONTROL_BYTES=4096
MAX_STATUS_BYTES=2*1024*1024
MAX_IMAGE_BYTES=16*1024*1024
RECORD_ID=re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}\Z')
ACK_KEYS={'sequence','epoch','clip','future_frame_index','produced_at_unix','browser_display_unix',
    'browser_time_origin_ms','display_perf_ms','clock_offset_estimate_ms','clock_uncertainty_ms'}
IMAGE_TYPES={'.jpg':'image/jpeg','.jpeg':'image/jpeg','.png':'image/png',
    '.webp':'image/webp','.gif':'image/gif','.avif':'image/avif'}


def read_record(path):
    try:
        if path.is_symlink():raise ValueError('Symlink record not served')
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


def safe_id(value):
    if not isinstance(value,str) or not RECORD_ID.fullmatch(value):
        raise ValueError('Invalid record ID')
    return value


def bundle(run,names):
    result={};errors=[]
    for key,name in names.items():
        record,_,error=read_record(run/name)
        result[key]=record
        if error:errors.append(error)
    return {**result,'read_errors':errors}


def runtime_evidence(run):
    """Current run facts, separate from the historical literature inventory."""
    result=bundle(run,{'launch':'launch.json','scorer_launch':'scorer-launch.json'})
    latest,_,error=read_record(run/'latest.json')
    if error:result['read_errors'].append(error)
    result['latest_identity']={key:latest.get(key) for key in
        ('id','sequence','epoch','clip','route','source_timestamp_s','source_elapsed_s')}
    result['feature_trace']=latest.get('feature_trace',{})
    result['publication']={}
    epoch,sequence=latest.get('epoch'),latest.get('sequence')
    if all(type(value) is int and 0<=value<=2**31-1 for value in (epoch,sequence)):
        directory=run/'publication'
        if directory.is_symlink():result['read_errors'].append('发布记录目录不能是符号链接')
        else:
            name=f'e{epoch:05d}-s{sequence:06d}.json'
            record,_,error=read_record(directory/name)
            if error:result['read_errors'].append(error)
            elif record.get('id',name[:-5])==name[:-5]:result['publication']=record
    result['files']={'launch':'launch.json','scorer_launch':'scorer-launch.json',
        'latest':'latest.json','publication':latest.get('publication_record')}
    return result


def validate_display_ack(value,record):
    """Client timestamp evidence, never a claim of exact photons/network latency."""
    if not isinstance(value,dict) or set(value)!=ACK_KEYS:
        raise ValueError('Unexpected display acknowledgement fields')
    for key in ('sequence','epoch'):
        if type(value[key]) is not int or not 0<=value[key]<=2**31-1:raise ValueError('Invalid output identity')
    index=value['future_frame_index']
    if type(index) is not int or not 1<=index<=8:raise ValueError('Invalid future frame index')
    frames=record.get('prediction_frames')
    if not isinstance(frames,list) or len(frames)<=index or not isinstance(frames[index],str) or not frames[index]:
        raise ValueError('Acknowledged future frame not present in output')
    if value['clip'] not in CLIPS:raise ValueError('Unknown clip')
    for key in ACK_KEYS-{'sequence','epoch','clip','future_frame_index'}:
        if (type(value[key]) not in (int,float) or not math.isfinite(value[key])
                or (key!='clock_offset_estimate_ms' and value[key]<0)):
            raise ValueError('Invalid browser timestamp')
    for key in ('sequence','epoch','clip','produced_at_unix'):
        if record.get(key)!=value[key]:raise ValueError('Acknowledgement output does not match recorded output')
    # Browser performance time origin plus monotonic tick identifies the same
    # browser event as its Unix estimate; no host/browser clock equality assumed.
    reconstructed=(value['browser_time_origin_ms']+value['display_perf_ms'])/1000
    if abs(reconstructed-value['browser_display_unix'])>.02:
        raise ValueError('Browser timestamp fields are inconsistent')
    return dict(value)


def recorded_output(run,value):
    """Only current identity or its fixed immutable filename; no user paths."""
    if not isinstance(value,dict):raise ValueError('Expected acknowledgement object')
    for key in ('sequence','epoch'):
        if type(value.get(key)) is not int or not 0<=value[key]<=2**31-1:
            raise ValueError('Invalid output identity')
    latest,_,_=read_record(run/'latest.json')
    if all(latest.get(key)==value.get(key) for key in ('sequence','epoch','clip','produced_at_unix')):
        return latest
    directory=run/'predictions'
    if directory.is_symlink():raise ValueError('Immutable directory cannot be a symlink')
    name=f"e{value['epoch']:05d}-s{value['sequence']:06d}.json"
    record,_,error=read_record(directory/name)
    if error or not record:raise ValueError('Recorded output unavailable')
    return record


def write_ack(run,value,record,now=None):
    received=time.time() if now is None else now
    result={**value,'server_received_unix':received,
        'measurement':'Selected future frame image load plus two requestAnimationFrame callbacks while in viewport; not physical scanout',
        'clock_calibration':'Client estimates server offset from status request midpoint; not an exact synchronized clock',
        'exact_display_latency_verified':False}
    display_estimate=value['browser_display_unix']+value['clock_offset_estimate_ms']/1000
    result['browser_display_server_estimate_unix']=display_estimate
    # produced_at_unix identifies the output but precedes atomic publication.
    # Publication is measured only by the separate post-replace worker record.
    identity=f"e{value['epoch']:05d}-s{value['sequence']:06d}"
    publication_dir=run/'publication'
    publication,_,error=({},None,'symlink') if publication_dir.is_symlink() else read_record(publication_dir/(identity+'.json'))
    published=publication.get('published_at_unix')
    valid=(not error and type(published) in (int,float) and math.isfinite(published)
        and value['produced_at_unix']<=published<=received
        and publication.get('id',identity)==identity)
    result['published_at_unix']=published if valid else None
    result['publication_timing_status']='measured_post_replace' if valid else 'not_available'
    result['publication_to_display_estimate_seconds']=display_estimate-published if valid else None
    result['publication_record']='publication/'+identity+'.json' if valid else None
    if type(record.get('input_captured_at_unix')) in (float,int) and math.isfinite(record['input_captured_at_unix']):
        result['input_to_display_estimate_seconds']=display_estimate-record['input_captured_at_unix']
    result['output_id']=record.get('id')
    with (run/'display-acks.jsonl').open('a',encoding='utf-8') as output:
        output.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');output.flush()
    return result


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
        self.ack_lock=threading.Lock();self.ack_keys=deque(maxlen=4096)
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
        if path=='/api/evaluations':
            return self._json(200,bundle(self.server.run,{'index':'evaluation-index.json',
                'summary':'evaluation-summary.json','protocol':'scorer-launch.json'}))
        if path=='/api/evidence':
            result=bundle(self.server.run,{'evidence':'evidence.json','independence':'data-independence.json',
                'runtime':'runtime-evidence.json','audit':'independent-audit.json'})
            result['live_runtime']=runtime_evidence(self.server.run)
            return self._json(200,result)
        if path=='/api/evaluation':
            try:
                query=parse_qs(urlsplit(self.path).query,keep_blank_values=True,strict_parsing=True)
                if set(query)!={'id'} or len(query['id'])!=1:raise ValueError('One ID required')
                identity=safe_id(query['id'][0])
            except ValueError:return self._json(400,{'error':'Invalid evaluation ID'})
            directory=self.server.run/'evaluations'
            if directory.is_symlink():return self._json(403,{'error':'Evaluation directory cannot be a symlink'})
            value,mtime,error=read_record(directory/(identity+'.json'))
            if error:return self._json(503,{'error':error})
            if mtime is None:return self._json(404,{'error':'Evaluation not available'})
            return self._json(200,value)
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
                with resolved.open('rb') as source:body=source.read(MAX_IMAGE_BYTES+1)
                if len(body)>MAX_IMAGE_BYTES:return self._json(413,{'error':'Public image too large'})
                return self._reply(200,body,IMAGE_TYPES[candidate.suffix.lower()],head)
            except (OSError,ValueError):return self._json(404,{'error':'Image not found'})
        return self._json(404,{'error':'Not found'})

    def do_POST(self):
        if not self._trusted_request():return self._json(403,{'error':'Local origin required'})
        path=urlsplit(self.path).path
        if path not in ('/api/control','/api/display-ack'):return self._json(404,{'error':'Not found'})
        if self.headers.get('Content-Type','').split(';')[0].strip().lower()!='application/json':
            return self._json(415,{'error':'application/json required'})
        try:length=int(self.headers.get('Content-Length',''))
        except ValueError:return self._json(411,{'error':'Content-Length required'})
        if not 0<length<=MAX_CONTROL_BYTES:return self._json(413,{'error':'Control payload too large or empty'})
        if self.headers.get('Transfer-Encoding'):return self._json(400,{'error':'Transfer encoding unsupported'})
        try:value=json.loads(self.rfile.read(length))
        except (ValueError,UnicodeError):return self._json(400,{'error':'Invalid control payload'})
        if path=='/api/display-ack':
            try:
                output=recorded_output(self.server.run,value)
                value=validate_display_ack(value,output)
            except (ValueError,TypeError):return self._json(409,{'error':'Display identity or timestamps do not match recorded output'})
            key=(value['epoch'],value['clip'],value['sequence'],value['produced_at_unix'],value['future_frame_index'])
            with self.server.ack_lock:
                if key in self.server.ack_keys:return self._json(200,{'accepted':True,'duplicate':True})
                try:record=write_ack(self.server.run,value,output)
                except OSError:return self._json(500,{'error':'Could not record display acknowledgement'})
                self.server.ack_keys.append(key)
            return self._json(202,{'accepted':True,**record})
        try:value=validate_control(value)
        except ValueError:return self._json(400,{'error':'Invalid control payload'})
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
