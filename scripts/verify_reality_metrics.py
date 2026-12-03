"""Independent NumPy recomputation of saved 8-bit predictions; no model imports."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluation',type=Path,required=True);args=p.parse_args();root=args.evaluation
    summary=json.loads((root/'summary.json').read_text())
    prediction=np.load(root/'predictions.npy',mmap_mode='r');target=np.load(root/'targets.npy',mmap_mode='r')
    visible=np.load(root/'visible.npy',mmap_mode='r')
    per=np.load(root/'per-frame-metrics.npz',allow_pickle=False)
    if len(set(per['tokens'].tolist()))!=len(prediction):raise ValueError('Duplicate evaluated pairs')
    values=[];observed=[]
    for i in range(0,len(prediction),128):
        error=((prediction[i:i+128].astype(np.float64)-target[i:i+128])/255)**2
        values.extend(error.mean(axis=(1,2,3)).tolist())
        mask=visible[i:i+128]
        observed.extend(np.divide((error*mask[...,None]).sum((1,2,3)),3*mask.sum((1,2)),out=np.full(len(mask),np.nan),where=mask.sum((1,2))>0).tolist())
    values=np.asarray(values);observed=np.asarray(observed)
    np.testing.assert_allclose(values,per['values'][:,0],rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(observed,per['values'][:,3],rtol=1e-10,atol=1e-12,equal_nan=True)
    psnr=float((-10*np.log10(np.maximum(values,1e-12))).mean())
    np.testing.assert_allclose(psnr,summary['metrics']['PSNR_dB'],rtol=1e-10)
    result={'passed':True,'pairs':len(values),'MSE_RGB_0_1':float(values.mean()),'PSNR_dB':psnr,
            'scope':'independent NumPy recomputation of PSNR and per-frame full/observed MSE; SSIM not independently recomputed'}
    (root/'numpy-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
