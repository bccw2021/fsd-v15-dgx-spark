"""Isolated loopback HTTP contract checks; no live run, model, or GPU access."""
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import serve_miniworld_verified as server


def payload(sequence=7,frame=1):
    return dict(sequence=sequence,epoch=2,clip='night',produced_at_unix=1000.,
        future_frame_index=frame,
        browser_display_unix=1000.15,browser_time_origin_ms=999000.,display_perf_ms=1150.,
        clock_offset_estimate_ms=20.,clock_uncertainty_ms=5.)


class PureTests(unittest.TestCase):
    def test_ack_validates_identity_clocks_and_preserves_estimate_status(self):
        value=payload();record={'id':'e00002-s000007','sequence':7,'epoch':2,'clip':'night',
            'produced_at_unix':1000.,'input_captured_at_unix':998.8,
            'prediction_frames':[f'prediction-{i}.jpg' for i in range(9)]}
        self.assertEqual(server.validate_display_ack(value,record),value)
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            missing=server.write_ack(run,value,record,now=1000.3)
            self.assertIsNone(missing['publication_to_display_estimate_seconds'])
            self.assertEqual(missing['publication_timing_status'],'not_available')
            (run/'publication').mkdir()
            (run/'publication/e00002-s000007.json').write_text('{"published_at_unix":1000.05}')
            written=server.write_ack(run,value,record,now=1000.3)
            self.assertAlmostEqual(written['publication_to_display_estimate_seconds'],.12)
            self.assertAlmostEqual(written['input_to_display_estimate_seconds'],1.37)
            self.assertFalse(written['exact_display_latency_verified'])
            self.assertEqual(written['server_received_unix'],1000.3)
        for key,bad in [('sequence',True),('epoch',-1),('clip','day'),('produced_at_unix',1001.),
                        ('browser_display_unix',1005.),('display_perf_ms',float('nan')),
                        ('future_frame_index',0),('future_frame_index',9),('future_frame_index',True),
                        ('clock_uncertainty_ms',-1),('clock_offset_estimate_ms',float('inf'))]:
            with self.subTest(key=key):
                with self.assertRaises(ValueError):server.validate_display_ack({**value,key:bad},record)
        with self.assertRaises(ValueError):server.validate_display_ack(value,{**record,'prediction_frames':['seed.jpg']})
        with self.assertRaises(ValueError):server.validate_display_ack({k:v for k,v in value.items() if k!='future_frame_index'},record)

    def test_id_and_loopback_only(self):
        self.assertEqual(server.safe_id('e00002-s000007'),'e00002-s000007')
        for value in ('../secret','a/b','a.json','', 'x'*97, '\\',None):
            with self.subTest(value=value),self.assertRaises(ValueError):server.safe_id(value)
        with self.assertRaises(ValueError):server.OnlineServer(('0.0.0.0',0),Path('/tmp'))

    def test_invalid_records_and_heartbeat_do_not_probe_host_pid(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);(run/'status.json').write_text('{"container_pid":1,"state":"running"}')
            os.utime(run/'status.json',(100,100));(run/'latest.json').write_text('{"latency":NaN}')
            with patch('os.kill',side_effect=AssertionError('Host process probing forbidden')):
                snapshot=server.status_snapshot(run,now=102)
            self.assertTrue(snapshot['health']['heartbeat_recent'])
            self.assertIsNone(snapshot['health']['process_alive']);self.assertEqual(snapshot['latest'],{})
            self.assertEqual(len(snapshot['health']['read_errors']),1)
            self.assertFalse(server.status_snapshot(run,now=104)['health']['heartbeat_recent'])


class JavaScriptTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'),'Node.js unavailable; HTTP tests still run')
    def test_same_horizon_four_images_missing_values_and_evidence_render(self):
        # A tiny DOM fixture exercises data binding, not browser layout or paint.
        javascript=r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
(async()=>{
class Element {
 constructor(){this.children=[];this.style={};this.dataset={};this.classList={toggle(){}};this.value='';}
 append(...xs){this.children.push(...xs);}replaceChildren(...xs){this.children=[...xs];}
 getBoundingClientRect(){return {width:448,height:256,top:0,left:0,bottom:256,right:448};}
 getContext(){return new Proxy({},{get:(o,k)=>o[k]||(()=>{}),set:(o,k,v)=>(o[k]=v,true)});}
}
const nodes=new Map(),document={visibilityState:'visible',getElementById(id){if(!nodes.has(id))nodes.set(id,new Element());return nodes.get(id);},createElement(){return new Element();},createTextNode(text){return {textContent:text};}};
const raf=[],acks=[];
const context={document,window:{devicePixelRatio:1,innerHeight:900,innerWidth:1000,addEventListener(){}},performance:{timeOrigin:1000000,now:()=>50},URL,console,
setTimeout(){},setInterval(){},fetch:(url,options)=>{if(url==='/api/display-ack'){acks.push(JSON.parse(options.body));return Promise.resolve({ok:true,json:async()=>({accepted:true})});}return new Promise(()=>{});},requestAnimationFrame:fn=>raf.push(fn),crypto:{randomUUID:()=> 'fixture'},Image:Element};
vm.createContext(context);const html=fs.readFileSync(process.argv[1],'utf8');vm.runInContext(html.match(/<script>([\s\S]*)<\/script>/)[1],context);
assert.equal(vm.runInContext('evaluationFollow',context),false);
vm.runInContext(`indexRecords=[{id:'not-ready',status:'waiting'},{id:'first-paired',video_status:'paired'}];pinFirstAvailableEvaluation();`,context);
assert.equal(vm.runInContext('evaluationID',context),'first-paired');
vm.runInContext(`indexRecords.unshift({id:'newest',status:'paired'});pinFirstAvailableEvaluation();`,context);
assert.equal(vm.runInContext('evaluationID',context),'first-paired');
nodes.get('evalLatest').onclick();assert.equal(vm.runInContext('evaluationID',context),'newest');
vm.runInContext(`indexRecords.unshift({id:'later',status:'paired'});pinFirstAvailableEvaluation();`,context);
assert.equal(vm.runInContext('evaluationID',context),'newest');assert.equal(vm.runInContext('evaluationFollow',context),false);
vm.runInContext(`evaluation={id:'e00002-s000007',clip:'night',epoch:2,frames:Array.from({length:8},(_,i)=>({horizon_s:(i+1)/10,frame_index:100+2*(i+1),prediction_image:'p'+i+'.png',truth_image:'t'+i+'.png',baseline_image:'b'+i+'.png',error_image:'e'+i+'.png',metrics:{model:{lpips:.2,ssim:.8,psnr_db:25},repeat_current:{lpips:.3,ssim:.7,psnr_db:24}}})),trajectory:{},video:{}};evaluationFrame=3;evaluationFollow=false;renderEvaluation();`,context);
for(const [id,prefix] of [['evalPrediction','p'],['evalTruth','t'],['evalBaseline','b'],['evalError','e']])assert(nodes.get(id).src.startsWith('/public/'+prefix+'3.png?'));
assert.equal(nodes.get('evalTarget').textContent,'+0.4 s');assert.equal(nodes.get('evalPinned').textContent,'已固定窗口');
assert.equal(nodes.get('evalMetrics').children[2].children[1].textContent,'—');
vm.runInContext(`evaluation={id:'waiting',status:'waiting'};renderEvaluation();`,context);
assert.equal(nodes.get('evalTruth').hidden,true);assert.equal(nodes.get('evalFrame').disabled,true);
vm.runInContext(`renderEvidence({evidence:{claims:[{claim:'共享权重',public_status:'待核实',local_status:'已推理',public_source:['javascript:bad','https://example.org/source'],local_evidence:['scripts/example.py'],limitations:'未共享特征'}]},independence:{common_unexposed:{conclusion:'共同未曝光路线为0'},current_demo_clips:[{clip:'day',video_partition:'dev',driver_partition:'train',independent_for_both_branches:false,label:'不是独立测试'}]}});`,context);
assert(nodes.get('independenceSummary').textContent.includes('共同未曝光路线为0'));
assert(nodes.get('independenceSummary').textContent.includes('不是独立测试'));
assert.equal(vm.runInContext(`imageURL('../outside','x')`,context),null);
vm.runInContext(`evaluation={id:'paired',status:'paired',trajectory:{oracle:{minADE_m:1.25,FDE_at_minADE_m:2.5,minFDE_m:.75},reference_note:'comma2k19 INS/GNSS/Vision fusion pose estimate; not independent physical ground truth'}};renderEvaluation();renderProtocol({metric:{name:'LPIPS-SqueezeNet',metric_version:'0.1',package_version:'0.1.4'},crop:'fixture crop'});renderTimelinessDetails({per_horizon:[{horizon_s:.1,n:4,late_fraction:1,display_n:2,display_late_fraction:.5,display_lateness_ms_mean:123,display_clock_uncertainty_ms_max:7}],driver_per_horizon:[{horizon_s:4,n:4,late_fraction:.25,lateness_ms_mean:-10}],initial_history_collection:[{epoch:2,clip:'day',driver_history_span_s:1.5,first_observation_to_first_anchor_s:1.5,first_observation_to_first_publish_s:2.8}]});`,context);
assert.equal(nodes.get('trajectoryMetrics').children[2].children[1].textContent,'1.250');
assert.equal(nodes.get('trajectoryMetrics').children[2].children[2].textContent,'2.500');
assert(nodes.get('trajectoryNote').textContent.includes('融合'));assert(!nodes.get('trajectoryNote').textContent.includes('INS/GNSS'));
assert(nodes.get('evalIdentity').textContent.includes('已配对'));
assert.equal(nodes.get('videoLatenessRows').children.length,1);assert.equal(nodes.get('driverLatenessRows').children.length,1);
assert.equal(nodes.get('initialHistoryRows').children.length,1);assert(nodes.get('metricProtocol').children.length>3);
vm.runInContext(`renderRuntimeSnapshot({comparisons:[{original_disclosure:'披露',local_implementation:'实现',runtime_evidence:'实际hook',current_status:'核实',limitations:'未共享特征'}]},{status:'passed',checks:1293,windows:[{id:'sample'}],max_absolute_error:{lpips:0,ssim:1e-9,psnr_db:1e-7,top1_ADE_m:0}});renderSummary({trajectory:{per_horizon:[{horizon_s:.5,top1_error_m:1,baseline_error_m:2},{horizon_s:4,top1_error_m:3,baseline_error_m:4}]},worst_trajectory:[{id:'failed-window',clip:'night',top1_ade_m:3,baseline_ade_m:1,delta_ade_m:2}]},{});`,context);
assert.equal(nodes.get('runtimeComparisons').children[0].children.length,5);
assert(nodes.get('auditSummary').textContent.includes('1293'));assert(nodes.get('auditSummary').textContent.includes('不等于独立泛化'));
assert.equal(nodes.get('worstTrajectoryRows').children[0].children[3].textContent,'2.000');
assert(nodes.has('driverErrorChart'));
// Preloading is not a display event: only the selected img load plus two RAFs
// produces one ACK for its exact frame, and frame swaps invalidate old callbacks.
vm.runInContext(`clockEstimate={offset:0,uncertainty:1};futureOutput={key:'2:night:7:1000',value:{epoch:2,clip:'night',sequence:7,produced_at_unix:1000}};futureFrames=[{url:'/public/f1.jpg',index:1},{url:'/public/f2.jpg',index:2}];framePosition=0;paintFuture();`,context);
assert.equal(acks.length,0);nodes.get('futureImage').onload();assert.equal(acks.length,0);
raf.shift()();await Promise.resolve();assert.equal(acks.length,0);raf.shift()();await Promise.resolve();await Promise.resolve();
assert.equal(acks.length,1);assert.equal(acks[0].future_frame_index,1);
vm.runInContext(`framePosition=1;paintFuture();`,context);nodes.get('futureImage').onload();raf.shift()();raf.shift()();await Promise.resolve();await Promise.resolve();
assert.equal(acks.length,2);assert.equal(acks[1].future_frame_index,2);
vm.runInContext(`framePosition=0;paintFuture();`,context);nodes.get('futureImage').onload();await Promise.resolve();assert.equal(acks.length,2);
vm.runInContext(`displayAcks.clear();paintFuture();`,context);nodes.get('futureImage').onload();vm.runInContext(`framePosition=1;paintFuture();`,context);raf.shift()();raf.shift()();await Promise.resolve();assert.equal(acks.length,2);
document.visibilityState='hidden';nodes.get('futureImage').onload();assert.equal(raf.length,0);assert.equal(acks.length,2);
console.log('Same-horizon, actual oracle/protocol/timing schema and per-visible-frame ACK tests passed');
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result=subprocess.run([shutil.which('node'),'-e',javascript,str(server.UI)],
            text=True,capture_output=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.run=Path(self.tmp.name)/'run';self.run.mkdir()
        for name in ('public','predictions','evaluations','publication'):(self.run/name).mkdir()
        self.record={'id':'e00002-s000007','sequence':7,'epoch':2,'clip':'night','produced_at_unix':1000.,
            'input_captured_at_unix':998.8,'prediction_frames':[f'f{i}.jpg' for i in range(9)],
            'feature_trace':{'shared_encoder_object':True,'shared_features':False}}
        self.save('latest.json',self.record);self.save('predictions/e00002-s000007.json',self.record)
        self.save('status.json',{'state':'running','container_pid':123})
        self.save('evaluation-index.json',{'records':[{'id':'e00002-s000007','status':'paired'}]})
        self.save('evaluation-summary.json',{'counts':{'unique_windows':1}})
        self.save('evaluations/e00002-s000007.json',{'id':'e00002-s000007','frames':[],'status':'waiting'})
        self.save('evidence.json',{'shared_weights':True,'shared_features':False})
        self.save('data-independence.json',{'new_heldout_evaluation':False})
        self.save('launch.json',{'command':'actual-worker-command'})
        self.save('scorer-launch.json',{'metric':{'package_version':'0.1.4'},'crop':'actual-crop'})
        self.save('runtime-evidence.json',{'status':'verified_metadata_snapshot','comparisons':[]})
        self.save('independent-audit.json',{'status':'passed','checks':1293})
        self.save('publication/e00002-s000007.json',{'id':'e00002-s000007','published_at_unix':1000.05})
        (self.run/'public'/'test.png').write_bytes(b'public-image-fixture')
        self.service=server.OnlineServer(('127.0.0.1',0),self.run)
        self.thread=threading.Thread(target=self.service.serve_forever,kwargs={'poll_interval':.005},daemon=True)
        self.thread.start()

    def tearDown(self):
        self.service.shutdown();self.service.server_close();self.thread.join(timeout=2);self.tmp.cleanup()

    def save(self,name,value):(self.run/name).write_text(json.dumps(value))

    def request(self,method,path,value=None,headers=None):
        connection=http.client.HTTPConnection('127.0.0.1',self.service.server_port,timeout=3)
        body=json.dumps(value) if value is not None else None
        headers={**({'Content-Type':'application/json'} if method=='POST' else {}),**(headers or {})}
        try:
            connection.request(method,path,body=body,headers=headers)
            response=connection.getresponse();data=response.read()
            return response.status,dict(response.getheaders()),data
        finally:connection.close()

    def test_fixed_evidence_endpoints_missing_and_waiting(self):
        for path,field in [('/api/evaluations','index'),('/api/evidence','independence'),('/api/status','capture')]:
            code,headers,raw=self.request('GET',path);self.assertEqual(code,200)
            self.assertIn(field,json.loads(raw));self.assertEqual(headers['Cache-Control'],'no-store')
        code,_,raw=self.request('GET','/api/evaluation?id=e00002-s000007')
        self.assertEqual(code,200);self.assertEqual(json.loads(raw)['status'],'waiting')
        self.assertEqual(self.request('GET','/api/evaluation?id=absent')[0],404)
        for query in ('id=../latest','id=%2e%2e%2flatest','id=x&id=y','id=','file=latest','id=x&path=y'):
            with self.subTest(query=query):self.assertEqual(self.request('GET','/api/evaluation?'+query)[0],400)
        self.assertEqual(self.request('GET','/predictions/e00002-s000007.json')[0],404)
        data=json.loads(self.request('GET','/api/evaluations')[2])
        self.assertEqual(data['protocol']['metric']['package_version'],'0.1.4')
        evidence=json.loads(self.request('GET','/api/evidence')[2])
        self.assertEqual(evidence['runtime']['status'],'verified_metadata_snapshot')
        self.assertEqual(evidence['audit']['checks'],1293)
        runtime=evidence['live_runtime']
        self.assertEqual(runtime['launch']['command'],'actual-worker-command')
        self.assertEqual(runtime['publication']['published_at_unix'],1000.05)
        self.assertFalse(runtime['feature_trace']['shared_features'])
        (self.run/'publication/e00002-s000007.json').unlink()
        (self.run/'publication/e00002-s000007.json').symlink_to(self.run/'launch.json')
        runtime=json.loads(self.request('GET','/api/evidence')[2])['live_runtime']
        self.assertEqual(runtime['publication'],{});self.assertTrue(runtime['read_errors'])

    def test_images_and_symlinks_cannot_escape_public_or_evaluations(self):
        self.assertEqual(self.request('GET','/public/test.png')[0],200)
        self.assertEqual(self.request('GET','/public/%2e%2e/latest.json')[0],403)
        (self.run/'public'/'leak.png').symlink_to(self.run/'latest.json')
        self.assertEqual(self.request('GET','/public/leak.png')[0],403)
        (self.run/'evaluations'/'linked.json').symlink_to(self.run/'latest.json')
        self.assertEqual(self.request('GET','/api/evaluation?id=linked')[0],503)
        with patch.object(server,'MAX_IMAGE_BYTES',2):self.assertEqual(self.request('GET','/public/test.png')[0],413)

    def test_control_does_not_claim_applied_or_change_worker_status(self):
        value={'action':'pause','clip':'night','nonce':'test-unique'}
        code,_,raw=self.request('POST','/api/control',value)
        self.assertEqual(code,202);self.assertFalse(json.loads(raw)['applied'])
        self.assertEqual(json.loads((self.run/'control.json').read_text()),value)
        self.assertEqual(json.loads((self.run/'status.json').read_text())['state'],'running')
        self.assertEqual(self.request('POST','/api/control',value)[0],409)
        self.assertEqual(list(self.run.glob('.control-*.tmp')),[])
        for invalid in ({**value,'action':'stop'},{**value,'clip':'test'},{**value,'nonce':'../path'},{**value,'file':'x'}):
            self.assertEqual(self.request('POST','/api/control',invalid)[0],400)

    def test_ack_uses_immutable_identity_after_latest_advances(self):
        self.save('latest.json',{**self.record,'sequence':8,'produced_at_unix':1002.})
        code,_,raw=self.request('POST','/api/display-ack',payload())
        self.assertEqual(code,202);self.assertFalse(json.loads(raw)['exact_display_latency_verified'])
        rows=(self.run/'display-acks.jsonl').read_text().splitlines();self.assertEqual(len(rows),1)
        self.assertEqual(json.loads(rows[0])['output_id'],'e00002-s000007')
        self.assertEqual(self.request('POST','/api/display-ack',payload())[0],200)
        self.assertEqual(len((self.run/'display-acks.jsonl').read_text().splitlines()),1)
        self.assertEqual(self.request('POST','/api/display-ack',payload(frame=8))[0],202)
        rows=(self.run/'display-acks.jsonl').read_text().splitlines()
        self.assertEqual([json.loads(row)['future_frame_index'] for row in rows],[1,8])
        self.assertEqual(self.request('POST','/api/display-ack',payload(frame=8))[0],200)
        self.assertEqual(self.request('POST','/api/display-ack',payload(frame=0))[0],409)
        self.assertEqual(self.request('POST','/api/display-ack',payload(frame=9))[0],409)
        self.assertEqual(self.request('POST','/api/display-ack',payload(9))[0],409)
        self.assertEqual(self.request('POST','/api/display-ack',{**payload(),'produced_at_unix':999.})[0],409)

    def test_origin_body_size_and_content_type_restrictions(self):
        for headers in ({'Origin':'null'},{'Origin':'https://evil.example'},{'Host':'evil.example'}):
            self.assertEqual(self.request('GET','/api/status',headers=headers)[0],403)
            self.assertEqual(self.request('POST','/api/display-ack',payload(),headers)[0],403)
        self.assertEqual(self.request('POST','/api/display-ack',payload(),{'Content-Type':'text/plain'})[0],415)
        self.assertEqual(self.request('POST','/api/control',{'payload':'x'*4097})[0],413)

    def test_ui_keeps_live_and_pinned_scored_views_and_clock_warning(self):
        code,_,body=self.request('GET','/');self.assertEqual(code,200)
        for text in ('id="live"','id="evaluation"','id="evalSelect"','id="evalFrame"',
                     'id="evalTruth"','id="evalBaseline"','id="evalError"',
                     'clock_uncertainty_ms','不是物理','min-width:700px','id="independenceDetails"'):
            self.assertIn(text.encode(),body)


if __name__=='__main__':unittest.main()
