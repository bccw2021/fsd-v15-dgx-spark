"""Diagnostic only. Re-detect the last frame, without changing any forecast."""
import sys
from .stages import RUN
from V4.score import vehicle_detector,cars,TRUTH,read,turn,REFERENCE,JOINT,np

def main(names):
    det=vehicle_detector.Detector(threads=2)
    key='curve-07'
    refs=read(TRUTH)['windows'][key]['frames']
    tn=np.load(JOINT/'truth'/f'{key}.npy')
    mask=turn.masks(REFERENCE/key,'anchor')['outside']
    for name in names:
        rgb=np.load(RUN/name/key/'rgb.npy')
        for i in [6,7,8]:
            d=det(rgb[i])
            a=cars.frame(key,i,tn[i],rgb[i],refs[i-1],d,mask[i-1])
            print(name,i,str(a)[:220], [[round(p) for p in j['xyxy']] for j in d])
if __name__=='__main__':main(sys.argv[1:])
