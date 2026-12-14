"""Contract checks for on-host job handling. No model required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import online as o
from .inputs import observations
from .driver_link import driver_history


class DriverLink(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/'live'
        o.root_init(self.root)
        self.opts = dict(sources=['day'], trajectory='driver', seed=17, mode='fast', horizon='short')

    def test_constraints(self):
        for args in (dict(horizon='long'), dict(mode='dense'), dict(sources=['day','nuscenes']),
                     dict(forwards=1),dict(decode_calls=2)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                o.create_job(self.root,{**self.opts,**args})
        self.assertEqual(o.create_job(self.root,self.opts)['trajectory'],'driver')
        self.assertEqual(o.create_job(self.root,{**self.opts,'sources':['day','night'],'mode':'fine'})['mode'],'fine')

    def test_causal_history(self):
        obs=observations('day')
        hist=driver_history('day',obs)
        self.assertEqual(hist.ids[3::4],[610,620,630,640])
        for key in ['ids','speeds','times','rgb','K']:
            bad=obs[key].copy()
            bad.flat[0]=1 if bad.flat[0]!=1 else 2
            with self.assertRaises(ValueError):driver_history('day',{**obs,key:bad})
        with self.assertRaises(ValueError):driver_history('nuscenes',obs)

    def test_reference_after_prediction(self):
        job=self.root/'jobs'/o.create_job(self.root,self.opts)['id']
        d=job/'0'
        d.mkdir()
        o.write(d/'driver.json',dict(available=True,shared=dict(sha256='123')))
        with patch('V2.atlas_views.driver_reference.driver_reference',return_value=dict(available=True)) as score:
            o.publish_once(self.root)
            score.assert_not_called()
            item=o.status(job)['items'][0]
            self.assertTrue(item['driver']['available'])
            self.assertIsNone(item['reference'])
            self.assertFalse(o.status(job)['finished'])
            o.write(d/'generated.json',dict(info=dict(source='day',shared_feature_trace=dict(
                driver_sha=o.file_hash(d/'driver.json'),sha256='123'))))
            np.save(d/'rgb.npy',np.zeros((9,64,112,3),dtype='uint8'))
            o.publish_once(self.root)
            score.assert_called_once()
            self.assertTrue(o.status(job)['items'][0]['reference']['available'])
            self.assertTrue(o.status(job)['finished'])

    def test_video_failure_keeps_prediction(self):
        job=self.root/'jobs'/o.create_job(self.root,self.opts)['id']
        d=job/'0'
        d.mkdir()
        o.write(d/'driver.json',dict(available=True))
        o.write(d/'error.json',dict(message='test'))
        o.publish_once(self.root)
        item=o.status(job)['items'][0]
        self.assertTrue(item['driver']['available'])
        self.assertFalse(item['reference']['available'])
        self.assertEqual(item['stage'],'failed')
