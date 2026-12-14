"""Read the frozen detail gate also below the camera margin. Keep a generator residual."""
import numpy as np
import torch
from V3.memory.gate import features,flatten,masks,LIMIT
from .rotate import readout as large

def angle(pose):
    return abs(np.rad2deg(np.arctan2(pose[-1,0,2],pose[-1,2,2])))

def readout(net,z,original,regions,pose,area,info):
    if angle(pose)>LIMIT:
        return large(net,z,original,regions,pose,area,info)
    current,generated=flatten(z),flatten(original)
    theta=np.rad2deg(np.arctan2(pose[4::4,0,2],pose[4::4,2,2]))
    x=features(current,generated,masks(regions['void']),generated.new_tensor(theta))
    weight=net(x)*.5
    y=torch.lerp(generated,current,weight).transpose(0,1)[None]
    info['readout']=dict(mode='half strength within crop',mean=float(weight.mean()),high=float(weight.max()))
    return torch.cat((original[:,:,:1],y.to(original)),2),None
