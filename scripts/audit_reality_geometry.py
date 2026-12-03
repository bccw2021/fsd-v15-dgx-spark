"""Independent pure-rotation image alignment audit for camera calibration."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.reality_geometry import intrinsics,rotate_image,reproject,transform_between
from scripts.navdp_intern_data import save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    manifest=json.loads((args.data/'manifest.json').read_text());h,w=manifest['image_hw']
    evidence=[];grids={}
    for split in ['train','val']:
        values=[]
        for record in [r for r in manifest['episodes'] if r['split']==split][:8]:
            folder=args.data/record['path'];poses=np.load(folder/'poses.npy')
            a=np.load(folder/'125cm_0deg-rgb.npy');b=np.load(folder/'125cm_30deg-rgb.npy')
            for frame in sorted({0,len(a)//2,len(a)-1}):
                transform=transform_between(poses[frame,0],poses[frame,1])
                if np.linalg.norm(transform[:3,3])>1e-4:raise ValueError('Pure rotation audit needs the same camera centre')
                row=[]
                for hfov in range(60,101):
                    warped,mask=rotate_image(a[frame],intrinsics(h,w,hfov),transform[:3,:3])
                    row.append(float(np.abs(warped-b[frame])[mask].mean()/255))
                values.append(row)
                evidence.append({'split':split,'scene':record['scene'],'episode':record['episode'],'frame':frame,'best_hfov_degrees':60+int(np.argmin(row)),'mae_at_79':row[19]})
        grids[split]=np.mean(values,axis=0).tolist()
    selected=60+int(np.argmin(grids['train']))
    # This check validates compatibility with the upstream setting, not a certified calibration.
    passed=abs(selected-79)<=2 and grids['val'][19]<.15
    args.output.mkdir(parents=True,exist_ok=True)
    result={'passed':passed,'upstream_hfov_degrees':79,'selected_from_train_degrees':selected,
            'validation_MAE_at_fixed79':grids['val'][19],'MAE_unit':'RGB absolute difference divided by 255',
            'evidence':evidence,'hfov_grid_degrees':list(range(60,101)),'mean_MAE':grids,
            'calibration_status':'upstream 79-degree assumption cross-checked photometrically; no per-frame intrinsic matrix in archive',
            'timestamp_status':'same parquet row and fixed relative poses; nominal record timestamps, not physical sensor exposure measurements'}
    save_json(args.output/'geometry-audit.json',result)
    print(json.dumps(result,ensure_ascii=False))
    if not passed:raise RuntimeError('Calibration audit failed; do not use this geometry for formal training')


if __name__=='__main__':main()
