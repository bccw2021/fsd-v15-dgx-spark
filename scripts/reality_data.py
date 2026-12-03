"""Causal, synchronized cross-view windows backed by existing Depth Pro 2 tokens."""
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from scripts.navdp_intern_data import CAMERAS
from scripts.reality_geometry import intrinsics, reproject, transform_between


class RealityPairs(Dataset):
    def __init__(self, root, split, limit=0):
        self.root = Path(root)
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        self.records = [e for e in self.manifest['episodes'] if e['split']==split and not e.get('duplicate_of')]
        self.items = [(ri,c,f) for ri,e in enumerate(self.records) for c in range(5) for f in e['pair_frames'][c]]
        if limit:
            self.items = self.items[:limit]
        if not self.items:
            raise ValueError('No paired frames')
        self.cache = OrderedDict()
        self.height, self.width = self.manifest['image_hw']
        self.k = intrinsics(self.height,self.width)

    def __len__(self):
        return len(self.items)

    def load(self, path):
        path = str(path)
        if path not in self.cache:
            self.cache[path] = np.load(path,mmap_mode='r',allow_pickle=False)
        self.cache.move_to_end(path)
        while len(self.cache)>64:
            self.cache.popitem(last=False)
        return self.cache[path]

    def token(self, index):
        ri,c,f = self.items[index];r=self.records[ri]
        return f"{r['scene']}/{r['episode']:06d}/{CAMERAS[c]}->{CAMERAS[(c+1)%5]}:{f}"

    def condition(self, ri, c, f):
        """Never reads target RGB, target depth, future poses or goal labels."""
        r=self.records[ri];folder=self.root/r['path'];target=(c+1)%5
        rgb=self.load(folder/f'{CAMERAS[c]}-rgb.npy')[f]
        depth=self.load(folder/f'{CAMERAS[c]}-depth.npy')[f].astype(np.float32)*.001
        pose=self.load(folder/'poses.npy')[f]
        transform=transform_between(pose[c],pose[target])
        warp,z,mask=reproject(rgb,depth,self.k,transform)
        feature=np.array(self.load(r['features'][CAMERAS[c]]['path'])[f],np.float32)
        # 224x224 UVE input has letterbox bands; retain them as part of the recorded contract.
        view=np.concatenate([transform[:3,:3].ravel(),transform[:3,3],
            [self.k[0,0]/self.width,self.k[1,1]/self.height,self.k[0,2]/self.width,self.k[1,2]/self.height]]).astype(np.float32)
        return {'features':feature,'geometry':np.stack([np.log1p(z)/np.log(11),mask.astype(np.float32)]).astype(np.float32),
                'view':view,'source':rgb.copy(),'geometry_rgb':warp,'depth_proxy':z,'visible':mask}

    def __getitem__(self,index):
        ri,c,f=self.items[index];r=self.records[ri];folder=self.root/r['path'];target=(c+1)%5
        current=self.condition(ri,c,f)
        # Teacher image is stored separately and is never passed to model.forward/sample.
        truth=np.array(self.load(folder/f'{CAMERAS[target]}-rgb.npy')[f],np.float32)/127.5-1
        valid=self.load(folder/'valid.npy')
        poses=self.load(folder/'poses.npy');times=self.load(folder/'times.npy')
        previous_valid=bool(f>0 and valid[f-1,c].all() and abs(times[f]-times[f-1]-1/30)<1e-4
                            and np.linalg.norm(poses[f,c,:3,3]-poses[f-1,c,:3,3])<.4)
        previous=self.condition(ri,c,f-1) if previous_valid else current
        motion=transform_between(poses[f-1,target],poses[f,target]) if previous_valid else np.eye(4)
        value={k:torch.from_numpy(np.array(v,copy=True)) for k,v in current.items()}
        value.update(target=torch.from_numpy(truth.transpose(2,0,1)),
                     previous_features=torch.from_numpy(previous['features']),
                     previous_geometry=torch.from_numpy(previous['geometry']),
                     previous_view=torch.from_numpy(previous['view']),
                     previous_depth=torch.from_numpy(previous['depth_proxy']),
                     previous_motion=torch.tensor(motion,dtype=torch.float32),
                     previous_valid=torch.tensor(previous_valid),
                     token=self.token(index),scene=r['scene'],episode=r['episode'],
                     source_camera=c,target_camera=target,frame=f,recorded_timestamp=float(times[f]))
        return value


def move_batch(batch,device):
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}


def previous_warp(images,batch,k):
    """Warp generated history using only past source-derived depth and observed motion."""
    result=[];masks=[]
    for i,image in enumerate(images.detach().float().cpu().numpy()):
        if not bool(batch['previous_valid'][i]):
            result.append(np.zeros_like(image));masks.append(np.zeros((1,*image.shape[1:]),np.float32));continue
        warp,_,mask=reproject(image.transpose(1,2,0),batch['previous_depth'][i].cpu().numpy(),k,
                              batch['previous_motion'][i].cpu().numpy())
        result.append(warp.transpose(2,0,1));masks.append(mask[None].astype(np.float32))
    return torch.as_tensor(np.stack(result),device=images.device),torch.as_tensor(np.stack(masks),device=images.device)
