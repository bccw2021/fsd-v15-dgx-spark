"""Regression checks for the locked V4.1-A frame-level evaluation."""
import unittest

from V4.diagnose.score import (STAGES, assign, count_boxes, diagnose_box, gates,
                               transitions)


def box(x, y=0, size=12):
    return {'xyxy':[x,y,x+size,y+size]}


class TestBoxes(unittest.TestCase):
    def test_cutoff_and_offsets(self):
        # dx=4 on a 12x12 box gives exactly IoU 0.5.
        real = [box(0)]
        self.assertEqual(assign(real,[box(4)])[0]['overlap'], .50)
        self.assertEqual(assign(real,[box(5)]), [])
        r = diagnose_box(real[0], [box(4,3)], 0)
        self.assertEqual((r['dx_px'], r['dy_px'], r['center_px']), (4,3,5))
        self.assertEqual(r['area_ratio'], 1.)
        self.assertEqual(diagnose_box(real[0],[box(5)],None)['status'], 'near')
        self.assertEqual(diagnose_box(real[0],[box(10)],None)['status'], 'weak')
        self.assertEqual(diagnose_box(real[0],[box(12)],None)['status'], 'disjoint')
        self.assertEqual(diagnose_box(real[0],[],None)['status'], 'no_detection')

    def test_conflict(self):
        real = [box(0), box(1)]
        pred = [box(1)]
        only, = assign(real,pred)
        self.assertEqual(only['real_index'],1)
        self.assertEqual(diagnose_box(real[0],pred,None)['status'],'conflict')

    def test_same_frame_reference_not_box_order(self):
        # Stage pattern 101, 010, 111, 000. Reorder indices to ensure
        # comparisons use real_index rather than detection order or count.
        labels = [box(0),box(20),box(40),box(60)]
        truth = [[] for _ in range(7)]+[labels]
        data = {}
        for stage, indices in zip(STAGES,[(0,2),(1,2),(2,0)],strict=True):
            preds = [[] for _ in range(7)]+[[labels[i] for i in indices]]
            pairs = [dict(pairs=assign(a,b)) for a,b in zip(truth,preds,strict=True)]
            data[stage] = dict(predictions=preds,vehicle=pairs)
        visits = transitions(truth,data,data['wan']['vehicle'])
        self.assertEqual([b['pattern'] for b in visits[7]['boxes']],['101','010','111','000'])
        rows = [dict(transitions=visits)]
        end = count_boxes(rows,7)
        self.assertEqual(end,count_boxes(rows,4))
        self.assertEqual(end['baseline_vs_rgb'],dict(lost=1,gained=1,kept=1,neither=1))
        self.assertEqual(end['draft_vs_rgb']['kept'],2)
        self.assertEqual(end['rgb']['matched_center_mae_px'],0.)
        self.assertEqual(count_boxes(rows,0,7)['real'],0)
        self.assertIsNone(count_boxes(rows,0,7)['rgb']['matched_center_mae_px'])

    def test_development_thresholds(self):
        image = dict(lpips=.25,ssim=.75)
        full = dict(end=dict(matched=55,strict=47,real=170),late=dict(matched=277,real=683),
                    images=image.copy())
        right = dict(end=dict(matched=8,real=14),late=dict(matched=35,real=60))
        groups = dict(all=dict(stages=dict(rgb=full)),large_right=dict(stages=dict(rgb=right)))
        self.assertFalse(gates(groups,image)['image_vehicle_pass'])
        full['end']['matched'] += 1
        full['late']['matched'] += 1
        self.assertTrue(gates(groups,image)['image_vehicle_pass'])
        full['images']['lpips'] += 1e-6
        self.assertFalse(gates(groups,image)['image_vehicle_pass'])


if __name__ == '__main__':
    unittest.main()
