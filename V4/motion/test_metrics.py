"""CPU unit tests for paired scoring. No forecasts or artifact writes."""
from copy import deepcopy
import unittest

from . import metrics as m


class TestPairing(unittest.TestCase):
    def test_angle_is_common_then_route_equal(self):
        samples=[dict(key=str(i),route=route,stats={k:value for k in m.ANGLE_KEYS})
                 for i,(route,value) in enumerate([('one',.4),('one',.6),('two',1.5),('lost',10)])]
        summary=m.paired_angles(samples,['0','1','2'])
        self.assertEqual(summary['valid_windows'],3)
        self.assertEqual(summary['valid_routes'],2)
        self.assertEqual(summary['tracking_mae_deg'],1.)
        self.assertIsNone(m.paired_angles(samples,[])['tracking_mae_deg'])

    def test_timing_extra_included_once_and_percentiles(self):
        packet=dict(seconds=dict(first4=.4,total=.8,detector_cpu=.1),
                    intervention=dict(cpu_seconds=.125))
        self.assertAlmostEqual(m.latency(packet)['first4'],.525)
        self.assertAlmostEqual(m.latency(packet)['total'],.925)
        self.assertAlmostEqual(m.distribution([1.,2.,3.])['p95'],2.9)
        for invalid in (-1.,float('nan')):
            packet['intervention']['cpu_seconds']=invalid
            with self.assertRaises(ValueError):
                m.latency(packet)

    def test_strict_iou_and_zero_support(self):
        def frame(score):
            f=dict(matched_loose=0, real_pixels=0, real_outside_pixels=0,
                   sum_absolute_rgb=0, sum_outside_rgb=0)
            n=int(score is not None)
            return dict(f,matched=n,real=n,predicted=n,pairs=[{'overlap':score}] if n else [])
        row={'vehicle':[frame(None),frame(.59),frame(.60)]}
        self.assertIsNone(m.counts([row],0,1)['strict_precision'])
        self.assertIsNone(m.counts([row],0,1)['recall'])
        result=m.counts([row],0,3)
        self.assertEqual(result['matched'],2)
        self.assertEqual(result['strict'],1)
        self.assertEqual(result['strict_recall'],.5)

    def test_no_cross_frame_compensation(self):
        hit=dict(pairs=[dict(real_index=0)])
        miss=dict(pairs=[])
        pair={'key':'case','soft':dict(vehicle=[hit,miss,hit]),
              'trial':dict(vehicle=[miss,hit,hit])}
        self.assertEqual(m.transition([pair],0,3),dict(kept=1,lost=1,gained=1,delta=0))

    def test_cache_key_includes_stage_pixels(self):
        stages={s:dict(sha256=s) for s in m.a.STAGES}
        choice=dict(stages=stages)
        meta=dict(wan_sha256='wan',draft_sha256='changed',rgb_sha256='wan')
        self.assertEqual(m._cache(meta,[choice]),dict(wan=stages['wan']))

    @unittest.skipUnless((m.A/'soft/score.json').is_file(),'requires the V4.1-A local replay')
    def test_frozen_driver_and_reference(self):
        m.sources()
        refs=m.references()
        key='curve-14'
        pair={arm:m.receipt(m.A/arm,m.table(s)[key]) for arm,s in refs.items()}
        m.match_receipts(pair)
        altered=deepcopy(pair)
        altered['surface'][0]['selected']+=1
        with self.assertRaises(ValueError):
            m.match_receipts(altered)
        summary=m.compare(refs['soft'],refs,m.read(m.A/'soft/geometry.json'),m.A/'soft')
        self.assertEqual(len(summary['windows']),47)
        self.assertEqual(len(summary['by_route']),24)
        self.assertEqual(summary['groups']['all']['trial']['late']['matched'],383)
        self.assertEqual(summary['groups']['curve-15']['trial']['end']['matched'],6)
        self.assertEqual(summary['groups']['curve-14']['trial']['end']['matched'],0)
        self.assertEqual(summary['groups']['all']['transition']['end']['gained'],0)


if __name__=='__main__':
    unittest.main()
