"""No encoder/model/GPU: tests the shared observation/shape/time boundary."""
import copy
import inspect
from pathlib import Path
import sys
import unittest
from collections.abc import Mapping

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from miniworld_shared_uve_contract import (COMPATIBILITY, ENCODER_CONTRACT,
    ContractViolation, shared_uve_window, from_cached_observations, from_stream_observations)


def fixture():
    pixel=torch.arange(16*28,dtype=torch.float32).reshape(1,1,16,28)
    features=(pixel+torch.arange(4)[:,None,None,None]*500
        +torch.arange(384)[None,:,None,None]*.5).contiguous()
    stamp=torch.tensor([1000.,1000.1,1000.2,1000.3],dtype=torch.float64)
    signature={"contract":ENCODER_CONTRACT,"frozen":True,"window":4,"max_gap_s":.2,
        "compute_precision":"fp32; autocast and TF32 disabled","weights_sha256":"a"*64,
        "config_sha256":"b"*64,"implementation_sha256":"c"*64,"upstream_sha256":{"encoder.py":"d"*64}}
    kwargs={"history_timestamp_s":stamp,"history_speed_timestamp_s":stamp-.02,
        "history_speed_mps":torch.tensor([1.,2.,3.,4.]),"cutoff_timestamp_s":1000.3,
        "frame_scene_ids":["scene-A"]*4,"camera_id":"CAM_FRONT","source_id":"window-1",
        "reset_reasons":["manual_reset",None,None,None],"encoder_signature":signature}
    return features,kwargs


class AllowlistOnly(Mapping):
    def __init__(self,values):self.values=values;self.accessed=[]
    def __getitem__(self,key):
        self.accessed.append(key)
        if key not in self.values:raise AssertionError("Forbidden observation/label lookup: "+key)
        return self.values[key]
    def __iter__(self):raise AssertionError("Do not enumerate a mixed-label cache")
    def __len__(self):raise AssertionError("Do not inspect mixed-label container size")


class SharedUVEContractTests(unittest.TestCase):
    def test_exact_pool_order_latest_view_one_source_no_mutation_or_global_rng(self):
        features,kwargs=fixture();before=features.clone();rng=torch.get_rng_state().clone()
        features.requires_grad_();out=shared_uve_window(features,**kwargs)
        self.assertEqual(out.history_features.data_ptr(),features.data_ptr())
        self.assertEqual(out.video_last_features.data_ptr(),features[-1].data_ptr())
        self.assertFalse(out.history_features.requires_grad);self.assertFalse(out.driver_rgb_tokens.requires_grad)
        expected=features.detach().reshape(4,384,2,8,4,7).mean((3,5)).flatten(2).transpose(1,2)
        self.assertEqual(tuple(out.driver_rgb_tokens.shape),(4,8,384))
        torch.testing.assert_close(out.driver_rgb_tokens,expected,rtol=0,atol=0)
        video,valid=out.video_features(3)
        self.assertEqual(tuple(video.shape),(1,3,384,16,28));self.assertEqual(video.data_ptr(),features[-1].data_ptr())
        for i in range(3):self.assertTrue(torch.equal(video[0,i],features[-1]))
        self.assertEqual(tuple(valid.shape),(1,3,1,16,28));self.assertTrue(valid.eq(1).all())
        self.assertTrue(torch.equal(features,before));self.assertTrue(torch.equal(torch.get_rng_state(),rng))

    def test_actual_timestamps_dt_can_and_unknown_navigation_preserved(self):
        features,kwargs=fixture();out=shared_uve_window(features,**kwargs);driver=out.driver_observations()
        self.assertEqual(out.history_timestamp_s.dtype,torch.float64)
        self.assertTrue(torch.equal(out.history_timestamp_s,kwargs['history_timestamp_s']))
        self.assertTrue(torch.equal(out.history_dt_s,kwargs['history_timestamp_s']-kwargs['history_timestamp_s'][-1]))
        self.assertEqual(out.latest_can.speed_mps,4.);self.assertAlmostEqual(out.latest_can.age_s,.02)
        self.assertEqual(out.latest_can.timestamp_s,float(kwargs['history_speed_timestamp_s'][-1]))
        self.assertEqual(driver['speed'].dtype,torch.float32);self.assertEqual(driver['history_dt'].dtype,torch.float32)
        self.assertEqual(driver['navigation'],'unknown');self.assertFalse(driver['navigation_known'])
        self.assertIsNone(driver['navigation_timestamp_s']);self.assertTrue(driver['history_valid'].all())
        self.assertFalse({'target','actions','base','target_latents','rgb_labels'} & driver.keys())
        self.assertIn('not validated',COMPATIBILITY)
        self.assertEqual(out.metadata()['encoder_invocations'],0);self.assertFalse(out.metadata()['labels_read'])

    def test_offline_allowlist_never_reads_target_rgb_depth_seed_or_future_navigation(self):
        features,kw=fixture()
        values={"uve_features":features,"uve_reset_reasons":kw['reset_reasons'],
            "sample_id":"window-1","route":"scene-A",**{k:kw[k] for k in (
                'history_timestamp_s','history_speed_timestamp_s','history_speed_mps','cutoff_timestamp_s')}}
        cache=AllowlistOnly(values)
        actual=from_cached_observations(cache,encoder_signature=kw['encoder_signature'],camera_id='CAM_FRONT')
        expected=shared_uve_window(features,**kw)
        self.assertTrue(torch.equal(actual.driver_rgb_tokens,expected.driver_rgb_tokens))
        self.assertEqual(actual.history_features.data_ptr(),features.data_ptr())
        self.assertEqual(set(cache.accessed),set(values))
        self.assertFalse(any('target' in name or name in ('rgb','initial_latent','depth_m') for name in cache.accessed))

    def test_cached_and_streaming_consumers_match_without_an_encoder_object(self):
        features,kw=fixture();outputs=[]
        for i in range(4):
            outputs.append(AllowlistOnly({'features':features[i], 'timestamp_s':float(kw['history_timestamp_s'][i]),
                'scene_id':'scene-A','reset_reason':kw['reset_reasons'][i],'image_hw':(256,448),'focal_px':300.}))
        out=from_stream_observations(outputs,**{k:kw[k] for k in ('history_speed_timestamp_s','history_speed_mps',
            'cutoff_timestamp_s','encoder_signature','camera_id','source_id')})
        expected=shared_uve_window(features,**kw)
        self.assertTrue(torch.equal(out.history_features,expected.history_features))
        self.assertTrue(torch.equal(out.driver_rgb_tokens,expected.driver_rgb_tokens))
        self.assertTrue(torch.equal(out.video_last_features,expected.video_last_features))
        self.assertTrue(torch.equal(out.history_dt_s,expected.history_dt_s))
        self.assertNotIn('encoder',inspect.signature(shared_uve_window).parameters)

    def reject(self,features,kwargs,reason):
        with self.assertRaises(ContractViolation) as context:shared_uve_window(features,**kwargs)
        self.assertEqual(context.exception.reason,reason)

    def test_scene_reset_gaps_and_nonmonotonic_history_explicitly_rejected(self):
        changes=[('frame_scene_ids',['scene-A','scene-A','scene-B','scene-B'],'scene_boundary'),
            ('reset_reasons',['manual_reset',None,'time_gap',None],'encoder_discontinuity'),
            ('history_timestamp_s',[1000.,1000.1,1000.1,1000.3],'nonmonotonic_exposure'),
            ('history_timestamp_s',[999.9,1000.2,1000.25,1000.3],'history_gap'),
            ('frame_scene_ids',['scene-A']*3,'history_length'),
            ('reset_reasons',['unknown',None,None,None],'reset_provenance')]
        for key,value,reason in changes:
            f,k=fixture();k[key]=value
            with self.subTest(key=key):self.reject(f,k,reason)

    def test_future_or_stale_can_future_images_and_reversed_can_rejected(self):
        for kind in ('future_image','future_can','stale_can','reverse_can','speed','cutoff'):
            f,k=fixture()
            if kind=='future_image':k['cutoff_timestamp_s']=1000.2;reason='future_observation'
            elif kind=='future_can':k['history_speed_timestamp_s'][-1]=1000.31;reason='future_can'
            elif kind=='stale_can':k['history_speed_timestamp_s'][0]=999.8;reason='stale_can'
            elif kind=='reverse_can':k['history_speed_timestamp_s'][2]=1000.05;reason='nonmonotonic_can'
            elif kind=='speed':k['history_speed_mps'][-1]=71;reason='can_speed'
            else:k['cutoff_timestamp_s']=float('nan');reason='cutoff'
            with self.subTest(kind=kind):self.reject(f,k,reason)

    def test_precision_features_encoder_identity_and_legacy_source_are_rejected(self):
        for kind in ('half','shape','nan','timestamp_float32','independent','unfrozen','digest','gap_policy'):
            f,k=fixture()
            if kind=='half':f=f.half();reason='feature_shape'
            elif kind=='shape':f=f[:3];reason='feature_shape'
            elif kind=='nan':f[0,0,0,0]=float('nan');reason='nonfinite_features'
            elif kind=='timestamp_float32':k['history_timestamp_s']=k['history_timestamp_s'].float();reason='timestamp_precision'
            elif kind=='independent':k['encoder_signature']['contract']='DepthPro2-S-fp32-192x256-pool2x4-independent-v1';reason='encoder_identity'
            elif kind=='unfrozen':k['encoder_signature']['frozen']=False;reason='encoder_identity'
            elif kind=='digest':k['encoder_signature']['weights_sha256']='';reason='encoder_identity'
            else:k['encoder_signature']['max_gap_s']=.5;reason='encoder_identity'
            with self.subTest(kind=kind):self.reject(f,k,reason)

    def test_unknown_query_lengths_and_offline_reset_not_silently_padded(self):
        f,k=fixture();out=shared_uve_window(f,**k)
        for count in (0,-1,True,1.5):
            with self.subTest(count=count),self.assertRaises(ContractViolation):out.video_features(count)
        with self.assertRaises(ContractViolation) as c:
            from_stream_observations([],history_speed_timestamp_s=[],history_speed_mps=[],
                cutoff_timestamp_s=0,encoder_signature=k['encoder_signature'],camera_id='CAM_FRONT',source_id='x')
        self.assertEqual(c.exception.reason,'history_length')
        with self.assertRaises(ContractViolation) as c:
            from_cached_observations({'uve_reset_reasons':[None]*4},encoder_signature=k['encoder_signature'],camera_id='CAM_FRONT')
        self.assertEqual(c.exception.reason,'cache_reset_provenance')

    def test_stream_focal_scene_and_discontinuity_are_not_ignored(self):
        for mode in ('focal','shape','scene','reset'):
            f,k=fixture();outputs=[{'features':f[i],'timestamp_s':float(k['history_timestamp_s'][i]),
                'scene_id':'scene-A','reset_reason':k['reset_reasons'][i],'image_hw':(256,448),'focal_px':300.} for i in range(4)]
            if mode=='focal':outputs[2]['focal_px']=301.;reason='calibration_change'
            elif mode=='shape':outputs[2]['image_hw']=(192,256);reason='image_shape'
            elif mode=='scene':outputs[2]['scene_id']='scene-B';reason='scene_boundary'
            else:outputs[2]['reset_reason']='inference_error';reason='encoder_discontinuity'
            with self.subTest(mode=mode),self.assertRaises(ContractViolation) as c:
                from_stream_observations(outputs,**{name:k[name] for name in ('history_speed_timestamp_s',
                    'history_speed_mps','cutoff_timestamp_s','encoder_signature','camera_id','source_id')})
            self.assertEqual(c.exception.reason,reason)

    def test_outer_amp_does_not_change_fp32_pool_contract(self):
        f,k=fixture();expected=shared_uve_window(f,**k)
        with torch.autocast('cpu',dtype=torch.bfloat16):actual=shared_uve_window(f,**k)
        self.assertEqual(actual.driver_rgb_tokens.dtype,torch.float32)
        self.assertTrue(torch.equal(actual.driver_rgb_tokens,expected.driver_rgb_tokens))
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':
    torch.set_num_threads(2);unittest.main(verbosity=2)
