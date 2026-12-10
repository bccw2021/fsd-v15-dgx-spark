"""CPU-only transport tests; no model imports or production server startup."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import serve_miniworld_online as online


class SnapshotTests(unittest.TestCase):
    def test_freshness_is_file_heartbeat_not_container_pid_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            (run/'status.json').write_text(json.dumps({'state':'running','container_pid':999999}))
            (run/'capture.json').write_text(json.dumps({'frame_index':5,'image':'live-input.jpg'}))
            os.utime(run/'status.json',(100,100));os.utime(run/'capture.json',(101,101))
            with patch('os.kill',side_effect=AssertionError('Must not probe container PID')):
                snapshot=online.status_snapshot(run,now=102)
            self.assertTrue(snapshot['health']['heartbeat_recent'])
            self.assertEqual(snapshot['health']['status_age_seconds'],2)
            self.assertEqual(snapshot['capture']['frame_index'],5)
            self.assertIsNone(snapshot['health']['process_alive'])
            self.assertEqual(snapshot['latest'],{})
            self.assertFalse(online.status_snapshot(run,now=104)['health']['heartbeat_recent'])

    def test_partial_invalid_and_nonfinite_records_do_not_break_status_json(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            for raw in ['{', '[]', '{"latency":NaN}', '{"latency":Infinity}']:
                with self.subTest(raw=raw):
                    (run/'latest.json').write_text(raw)
                    snapshot=online.status_snapshot(run)
                    self.assertEqual(snapshot['latest'],{})
                    self.assertEqual(len(snapshot['health']['read_errors']),1)
                    json.dumps(snapshot,allow_nan=False)

    def test_nonloopback_rejected_before_binding(self):
        with self.assertRaisesRegex(ValueError,'Loopback'):
            online.OnlineServer(('0.0.0.0',0),Path('/tmp'))


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory()
        cls.run_dir=Path(cls.temporary.name)/'run';cls.run_dir.mkdir()
        (cls.run_dir/'public').mkdir()
        (cls.run_dir/'public'/'frame.jpg').write_bytes(b'fixture-image-bytes')
        (cls.run_dir/'status.json').write_text('{"state":"running","container_pid":123}')
        cls.server=online.OnlineServer(('127.0.0.1',0),cls.run_dir)
        cls.thread=threading.Thread(target=cls.server.serve_forever,kwargs={'poll_interval':.01},daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join(timeout=2)
        cls.temporary.cleanup()

    def request(self,method,path,body=None,headers=None):
        connection=http.client.HTTPConnection('127.0.0.1',self.server.server_port,timeout=3)
        try:
            connection.request(method,path,body=body,headers=headers or {})
            response=connection.getresponse()
            return response.status,dict(response.getheaders()),response.read()
        finally:connection.close()

    def post(self,payload,headers=None):
        return self.request('POST','/api/control',json.dumps(payload),
            headers or {'Content-Type':'application/json'})

    def test_root_status_and_public_image_only(self):
        status,headers,body=self.request('GET','/')
        self.assertEqual(status,200);self.assertIn('当前输入（1×回放）'.encode(),body)
        self.assertEqual(headers['Cache-Control'],'no-store')
        self.assertIn("frame-ancestors 'none'",headers['Content-Security-Policy'])
        status,_,body=self.request('GET','/api/status')
        self.assertEqual(status,200);self.assertEqual(json.loads(body)['status']['state'],'running')
        status,_,body=self.request('GET','/public/frame.jpg?v=5')
        self.assertEqual(status,200);self.assertEqual(body,b'fixture-image-bytes')
        self.assertEqual(self.request('GET','/status.json')[0],404)
        self.assertEqual(self.request('GET','/public/config.json')[0],404)

    def test_path_traversal_and_symlink_are_not_served(self):
        secret=Path(self.temporary.name)/'secret.jpg';secret.write_bytes(b'not-public')
        link=self.run_dir/'public'/'link.jpg';link.symlink_to(secret)
        inside=self.run_dir/'public'/'inside.jpg';inside.symlink_to(self.run_dir/'public'/'frame.jpg')
        for path in ['/public/%2e%2e/secret.jpg','/public/../status.json',
                     '/public/%2fetc/passwd.jpg','/public/a%5cb.jpg',
                     '/public/link.jpg','/public/inside.jpg']:
            with self.subTest(path=path):
                status,_,body=self.request('GET',path)
                self.assertEqual(status,403);self.assertNotIn(b'not-public',body)

    def test_foreign_host_origin_and_null_origin_rejected(self):
        for headers in [{'Host':'example.com'}, {'Origin':'https://example.com'}, {'Origin':'null'}]:
            with self.subTest(headers=headers):
                self.assertEqual(self.request('GET','/api/status',headers=headers)[0],403)
                headers={**headers,'Content-Type':'application/json'}
                self.assertEqual(self.post({'action':'pause','clip':'day','nonce':'foreign'},headers)[0],403)

    def test_pause_and_other_commands_queue_exactly_without_claiming_applied(self):
        for index,action in enumerate(['pause','resume','restart','select']):
            payload={'action':action,'clip':'night' if action=='select' else 'day','nonce':f'queue-{index}'}
            status,_,body=self.post(payload)
            self.assertEqual(status,202);self.assertFalse(json.loads(body)['applied'])
            self.assertEqual(json.loads((self.run_dir/'control.json').read_text()),payload)
            self.assertEqual(json.loads((self.run_dir/'status.json').read_text())['state'],'running')
            self.assertEqual(list(self.run_dir.glob('.control-*.tmp')),[])
        previous=(self.run_dir/'control.json').read_bytes()
        self.assertEqual(self.post(payload)[0],409)
        self.assertEqual((self.run_dir/'control.json').read_bytes(),previous)

    def test_invalid_controls_and_wrong_content_type_rejected(self):
        good={'action':'pause','clip':'day','nonce':'validation'}
        for payload in [None,[],{}, {**good,'action':'stop'}, {**good,'clip':'../../outside'},
                        {**good,'nonce':''},{**good,'nonce':'bad\nnonce'},
                        {**good,'nonce':'x'*129},{**good,'path':'elsewhere'}]:
            with self.subTest(payload=payload):self.assertEqual(self.post(payload)[0],400)
        self.assertEqual(self.post(good,{'Content-Type':'text/plain'})[0],415)
        self.assertEqual(self.request('POST','/api/control','x'*4097,{'Content-Type':'application/json'})[0],413)

    def test_atomic_replace_failure_retains_previous_command(self):
        before=(self.run_dir/'control.json').read_bytes() if (self.run_dir/'control.json').exists() else None
        with patch.object(online.os,'replace',side_effect=OSError('fixture disk failure')):
            self.assertEqual(self.post({'action':'pause','clip':'day','nonce':'failure-unique'})[0],500)
        self.assertEqual((self.run_dir/'control.json').read_bytes() if before is not None else None,before)
        self.assertEqual(list(self.run_dir.glob('.control-*.tmp')),[])


if __name__=='__main__':unittest.main()
