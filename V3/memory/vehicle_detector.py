"""Standalone, frozen CPU detector. No reads of training labels or replay futures."""
from __future__ import annotations
import ast
from pathlib import Path
import hashlib
import time

import numpy as np
from PIL import Image

MODEL=Path.home()/('Orbbec_LKB/.venv/lib/python3.12/site-packages/pyorbbecsdk/'
                   'examples/applications/object_detection/models/yolov5s.onnx')
WEIGHT_SHA='8bc25a47abdbe2fd23e30eb948746bf856b031ea3cc815166687f52db9f8c659'
CLASSES={2:'car',5:'bus',7:'truck'}
CONFIDENCE=.35
NMS=.45
MIN_SIDE=6
SIZE=640

def intersection(a,b):
    wh=np.maximum(np.minimum(a[2:],b[...,2:])-np.maximum(a[:2],b[...,:2]),0.)
    return wh[...,0]*wh[...,1]

def iou(a,b):
    overlap=intersection(a,b)
    return overlap/np.maximum(1.e-9,(a[2]-a[0])*(a[3]-a[1])+(b[...,2]-b[...,0])*(b[...,3]-b[...,1])-overlap)

def detect_boxes(raw,width,height,ww,hh,left,top):
    raw=raw[raw[:,4]>=CONFIDENCE].astype(np.float32)
    ids=raw[:,5:].argmax(-1)
    score=raw[:,4]*raw[np.arange(len(raw)),ids+5]
    good=np.isin(ids,list(CLASSES)) & (score>=CONFIDENCE)
    cand=raw[good,:4]
    ids,score=ids[good],score[good]
    boxes=np.concatenate([cand[:,:2]-.5*cand[:,2:],cand[:,:2]+.5*cand[:,2:]],axis=1)
    boxes[:,::2]=np.clip((boxes[:,::2]-left)*width/ww,0,width)
    boxes[:,1::2]=np.clip((boxes[:,1::2]-top)*height/hh,0,height)
    good=(boxes[:,2:]-boxes[:,:2]).min(axis=1)>=MIN_SIDE
    ids,score,boxes=ids[good],score[good],boxes[good]
    order=np.argsort(-score,kind='stable')
    out=[]
    while order.size:
        i=order[0]
        out.append(dict(label=CLASSES[int(ids[i])],score=float(score[i]),xyxy=boxes[i].tolist()))
        order=order[1:][iou(boxes[i],boxes[order[1:]])<=NMS]
    return out

class Detector:
    def __init__(self,path=MODEL,threads=3):
        import onnxruntime as ort
        path=Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=WEIGHT_SHA:
            raise ValueError('YOLOv5s weight changed')
        options=ort.SessionOptions()
        options.inter_op_num_threads=1
        options.intra_op_num_threads=threads
        options.add_session_config_entry('session.intra_op.allow_spinning','0')
        self.sess=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
        metadata=ast.literal_eval(self.sess.get_modelmeta().custom_metadata_map['names'])
        assert all(metadata[i]==name for i,name in CLASSES.items())
        self.info=dict(onnxruntime=ort.__version__,source=str(path),sha256=WEIGHT_SHA,
                       model='YOLOv5s COCO, ONNX FP16',threads=threads,provider='CPUExecutionProvider',
                       classes=list(CLASSES.values()),threshold=CONFIDENCE,nms=NMS,
                       min_side=MIN_SIDE,coordinates='xyxy 0-based half-open, native RGB frame pixels',
                       input='RGB uint8, 640 square bilinear letterbox pad=114, divide by 255')
    def __call__(self,rgb):
        h,w,c=rgb.shape
        if c!=3 or rgb.dtype!=np.uint8:
            raise ValueError('expected uint8 RGB')
        scale=SIZE/max(w,h)
        ww,hh=round(w*scale),round(h*scale)
        left,top=(SIZE-ww)//2,(SIZE-hh)//2
        image=np.full((SIZE,SIZE,3),114,dtype=np.uint8)
        image[top:top+hh,left:left+ww]=Image.fromarray(rgb).resize((ww,hh),Image.Resampling.BILINEAR)
        x=np.ascontiguousarray((image.transpose(2,0,1)[None].astype(np.float32)/255).astype(np.float16))
        raw=self.sess.run(['output0'],{'images':x})[0]
        assert raw.shape==(1,25200,85)
        return detect_boxes(raw[0],w,h,ww,hh,left,top)
