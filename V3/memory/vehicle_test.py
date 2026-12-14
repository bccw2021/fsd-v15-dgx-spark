"""Independent checks for source separation, box matching and empty coverage."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch as mock
import numpy as np
from .vehicle_detector import detect_boxes
from .vehicle_score import frame,pairs,group,aggregate
from .vehicle_labels import region
from .vehicle_cutoff import trace

def sample(x1,y1,x2,y2):
    return dict(xyxy=[x1,y1,x2,y2])

class TestVehicle(unittest.TestCase):
    def test_iou_no_duplicate(self):
        one=sample(0,0,10,10)
        half=sample(0,0,5,10)
        self.assertEqual(pairs([one],[half],.5)[0]['overlap'],.5)
        self.assertEqual(pairs([one],[half],.51),[])
        self.assertEqual(len(pairs([one],[half,one],.5)),1)
        self.assertEqual(pairs([one],[half,one],.5)[0]['pred_index'],1)
        self.assertEqual(len(pairs([one,half],[one],.5)),1)
        self.assertEqual(int(region([one,half]).sum()),100)
    def test_empty(self):
        zero=np.zeros((256,448,3),np.uint8)
        blank=frame('trial',1,zero,zero,[],[],np.zeros(zero.shape[:2],bool))
        self.assertIsNone(aggregate([blank])['mae'])
        self.assertIsNone(aggregate([blank])['recall'])
        result=group([dict(key='trial',frames=[blank]*8,route='a',summary=aggregate([blank]*8))])
        self.assertEqual(result['route_mean']['mae']['routes'],0)
        self.assertIsNone(result['route_mean']['mae']['mean'])
    def test_frame_weight(self):
        black=np.zeros((256,448,3),np.uint8)
        outside=np.zeros(black.shape[:2],bool)
        one=sample(0,0,10,10)
        other=sample(20,0,30,10)
        a=frame('trial',1,black,black,[one],[one],outside)
        b=frame('trial',1,black,black+100,[one,other],[],outside)
        win=[a,b]*4
        r=group([dict(key='trial',frames=win,route='a',summary=aggregate(win))])
        self.assertAlmostEqual(r['route_mean']['recall']['mean'],.5)
        self.assertAlmostEqual(r['route_mean']['mae']['mean'],50)
        self.assertAlmostEqual(r['pooled']['recall'],1/3)
        self.assertAlmostEqual(r['pooled']['mae'],200/3)
    def test_cutoff_only(self):
        from .vehicle_cutoff import ROOT
        seen=[]
        class Archive:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def __getitem__(self,key):
                seen.append(key)
                return {'wide':np.zeros((4,256,832,3),np.uint8),'ids':[2,4,6,8],'times':[1,2,3,4]}[key]
        class Detector:
            info={}
            def __call__(self,im):
                assert im.shape==(256,832,3)
                return []
        with mock('V3.memory.vehicle_cutoff.np.load',return_value=Archive()):
            d=trace(ROOT/'fake','wide','trial',8,Detector())
        self.assertEqual(seen,['wide','ids','times'])
        self.assertTrue(d['cutoff_only'])
    def test_nms(self):
        raw=np.zeros((4,85),np.float16)
        raw[:,:5]=[320,320,32,32,.9]
        raw[0,7]=1
        raw[1,12]=.8
        raw[2,5]=1
        raw[3,7]=.34
        boxes=detect_boxes(raw,832,256,640,197,0,221)
        self.assertEqual(len(boxes),1)
        self.assertEqual(boxes[0]['label'],'car')

if __name__=='__main__':unittest.main()
