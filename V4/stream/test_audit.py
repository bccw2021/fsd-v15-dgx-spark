"""Exercise the CPU gate on real, sealed Cruise packets and in-memory tampering."""
from copy import deepcopy
import unittest

from . import audit as a


class AuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score=a.read(a.OLD/'cruise/score47.json')
        cls.index=a.read(a.OLD/'cruise-47.json')
        cls.rows={r['key']:r for r in cls.score['windows']}
        cls.packets={}
        for key in ('tr2','curve-07'):
            cls.packets[key]=a.packet(a.OLD/'cruise',key,cls.index,cls.rows[key])

    def test_seal_and_unique_windows(self):
        for path,h in a.PIN.items():
            self.assertEqual(a.sha(path),h)
        a.check_index(self.index,self.rows,'cruise')
        changed=deepcopy(self.index)
        changed['keys'][-1]=changed['keys'][0]
        with self.assertRaisesRegex(ValueError,'incomplete pairing'):
            a.check_index(changed,self.rows,'cruise')

    def test_cpu_future_pixel_and_reconstruction_are_separate(self):
        packet=self.packets['curve-07']
        self.assertFalse(a.compare(packet,packet)['failed'])
        m,d,arr,g=packet
        changed=arr.copy()
        changed[0,17,0,2]^=1
        changed[8,10,20,:]^=1
        trial=a.compare((m,d,changed,g),packet)
        self.assertEqual(trial['failed'],['rgb'])
        self.assertEqual(trial['pixels']['current'],1)
        self.assertEqual(trial['pixels']['future'],1)
        self.assertEqual(trial['pixels']['per_frame'][8],1)

    def test_readout_and_source_drift_with_same_rgb(self):
        packet=self.packets['tr2']
        m,d,arr,g=packet
        changed=deepcopy(m)
        changed['trace']['source_sha256']=self.packets['curve-07'][0]['trace']['source_sha256']
        other=deepcopy(d)
        other['trajectories'][2][0][0]+=1e-5
        result=a.compare((changed,other,arr,g),packet)
        self.assertEqual(set(result['failed']),{'trace.source_sha256','driver'})

    def test_wrong_call_and_future_can_sample(self):
        d=a.read(a.OLD/'cruise/tr2/driver.json')
        meta=self.packets['tr2'][0]
        other=deepcopy(d)
        other['shared']['calls'][-1]-=1
        with self.assertRaisesRegex(ValueError,'call mismatch'):
            a.check_driver(other,meta)
        d['speed_timestamp_s'][-1]=d['history_timestamp_s'][-1]+.01
        with self.assertRaisesRegex(ValueError,'CAN or date'):
            a.check_driver(d,meta)

    def test_no_prepaid_prefix(self):
        m=dict(key='tr2',stream=dict(history={}))
        a.check_history(m)
        m['stream']['history']=dict(mode='graph',computed=16,prefix_hits=0,depth_skipped=12)
        a.check_history(m)
        m['stream']['history']['prefix_hits']=1
        with self.assertRaisesRegex(ValueError,'prepaid observations'):
            a.check_history(m)

    def test_deadlines_and_detector_cost(self):
        s=self.packets['curve-07'][0]['seconds']
        # The original decoder publishes its whole output at the end.
        timing=dict(s,first1=s['total'],first4=s['total'])
        a.check_timing(timing,s['detector_cpu'])
        target=a.deadlines([timing])
        self.assertEqual([v['before'] for v in target],[0]*8)
        self.assertAlmostEqual(target[0]['late_s']['median']-target[7]['late_s']['median'],.7)
        with self.assertRaisesRegex(ValueError,'timing scope'):
            a.check_timing(timing,0)
        with self.assertRaisesRegex(ValueError,'order'):
            a.check_timing(dict(timing,first1=s['total']+.01),s['detector_cpu'])


if __name__=='__main__':
    unittest.main()
