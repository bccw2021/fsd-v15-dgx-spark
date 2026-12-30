"""CPU-only pairing tests. No source capture or score is modified."""
from copy import deepcopy
import unittest

from . import metrics as m


class TestBins(unittest.TestCase):
    def test_boundary_overlap(self):
        for rect,expected in [([40,0,64,10],(True,True)),([380,0,408,10],(True,False)),
                              ([40.1,0,64,10],(False,True)),([370,0,407.9,10],(False,False))]:
            self.assertEqual(m.box_bins({'xyxy':rect}),dict(zip(('edge','small'),expected)))
        for rect in ([2,0,1,8],[-1,0,1,8],[0,0,449,8]):
            with self.assertRaises(ValueError):
                m.box_bins({'xyxy':rect})

    def test_truth_only_per_frame(self):
        def detections(ids):
            return dict(matched=len(ids),real=2,pairs=[dict(real_index=i) for i in ids])
        boxes=[dict(xyxy=[0,0,40,10]),dict(xyxy=[90,0,100,10])]
        pair=dict(key='K',truth_boxes=[boxes,boxes],
                  base=dict(vehicle=[detections([0]),detections([1])]),
                  trial=dict(vehicle=[detections([]),detections([0,1])]))
        self.assertEqual(m.transitions([pair],0,2),
                         dict(real=4,base=2,trial=2,kept=1,lost=1,gained=1,delta=0))
        self.assertEqual(m.transitions([pair],0,2,'edge'),
                         dict(real=2,base=1,trial=1,kept=0,lost=1,gained=1,delta=0))
        self.assertEqual(m.transitions([pair],0,2,'small')['kept'],1)
        for ids in ([0,0],[-1],[2]):
            pair['trial']['vehicle'][0]=detections(ids)
            with self.assertRaises(ValueError):
                m.transitions([pair],0,1)

    def test_zero_support(self):
        side=dict(vehicle=[dict(real=0,matched=0,pairs=[])])
        sample=dict(truth_boxes=[[]],base=side,trial=side)
        self.assertEqual(set(m.transitions([sample],0,1,'small').values()),{0})


@unittest.skipUnless((m.BASE/'score.json').is_file(),'requires the frozen B experiment')
class TestLocal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m.sources()
        cls.ref=m.read(m.BASE/'score.json')
        cls.windows=m.b.table(cls.ref)

    def test_experimental_step_budget_only(self):
        original=m.b.receipt(m.BASE,self.windows['curve-14'])
        altered=deepcopy(original)
        altered[1]['steps']=4
        altered[1]['trace']['method']['steps']=4
        m.check_pair(original,altered)
        for field in ('selected','target_c2w_m','noise_sha256','depth_sha256','input_sha256','history'):
            modified=deepcopy(altered)
            d,meta=modified
            if field=='selected':
                d[field]+=1
            elif field=='noise_sha256':
                meta['trace'][field]='other'
            elif field=='depth_sha256':
                meta['trace']['shared'][field]='other'
            else:
                meta[field]=None
            with self.assertRaises(ValueError):
                m.check_pair(original,modified)

    def test_identical_stages(self):
        from unittest.mock import patch
        labels=m.read(m.a.TRUTH)['windows']
        angles={w['key']:w['flow']['real']['angles_deg'] for w in m.read(m.a.METRICS)['windows']}
        for key in ('curve-14','curve-15'):
            w=self.windows[key]
            with patch.object(m,'RUN',m.BASE.parent):
                result=m.score_window(m.BASE.name,w,labels[key],angles[key],w['stages'])
            self.assertEqual(result['stages'],w['stages'])

    def test_full_pairing_against_frozen_b(self):
        geometry=m.read(m.BASE/'geometry.json')
        summary=m.compare(self.ref,self.ref,geometry,m.BASE)
        self.assertEqual(len(summary['windows']),47)
        self.assertEqual(len(summary['by_route']),24)
        self.assertFalse(summary['steps_changed'])
        g=summary['groups']['all']
        self.assertEqual(g['transition']['all_frames']['kept'],906)
        self.assertEqual(g['trial']['end']['real'],170)
        self.assertEqual(g['base']['end']['matched'],93)
        self.assertEqual(g['trial']['late']['matched'],414)
        self.assertEqual(g['edge']['end']['real'],51)
        self.assertEqual(g['edge']['end']['trial'],27)
        self.assertEqual(g['small']['late']['base'],60)
        self.assertEqual(g['small']['late']['real'],155)
        self.assertEqual(g['base']['angle']['valid_windows'],47)
        road=summary['groups']['curves']['trial']['road']['late']
        self.assertEqual(road['references'],1218)
        self.assertEqual(road['success'],0)
        self.assertAlmostEqual(road['edge_f1'],0.17459293551938243)
        geometry['windows']['curve-14']['frames'][7]['alignment_ms']+=1
        with self.assertRaises(ValueError):
            m.compare(self.ref,self.ref,geometry,m.BASE)


class ReferenceFormat(unittest.TestCase):
    def test_json_and_memory(self):
        from V4.parallax.metrics import same_reference
        import json
        sample=dict(raw_frame=2,alignment_ms=.1,camera_xy_m=.4,camera_yaw_deg=.1,
                    refs=dict(road=dict(candidates=2,mask_sha='a',points=[(1,2,3,4)])))
        record=json.loads(json.dumps(sample))
        self.assertTrue(same_reference(record,sample))
        record['refs']['road']['points'][0][1]+=1
        self.assertFalse(same_reference(record,sample))


if __name__=='__main__':
    unittest.main()
