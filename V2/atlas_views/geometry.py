"""OpenCV camera-to-world samples, packed as normalized intrinsics plus row-major [R|t]."""
import numpy as np
PATHS=('orbit_left','orbit_right','pan_left','pan_right')
def path(name,n):
    if name not in PATHS or n not in (61,121):raise ValueError((name,n))
    orbit=name.startswith('orbit')
    # One integer time axis makes corresponding poses bit-identical across densities.
    i=np.arange(0,121,120//(n-1))
    a=np.deg2rad(i*(.5 if orbit else .25))*(1 if name.endswith('right') else -1)
    p=np.tile(np.eye(4),(n,1,1))
    if orbit:
        p[:,0,3]=np.sin(a);p[:,2,3]=1-np.cos(a)
        a=-a
    p[:,0,0]=p[:,2,2]=np.cos(a)
    p[:,0,2]=np.sin(a);p[:,2,0]=-np.sin(a)
    return p
def pose16(poses,K,w=448,h=256):
    r=poses[:,:3,:3].transpose(0,2,1)
    rt=np.concatenate([r,-r@poses[:,:3,3:]],axis=2)
    # Calibration is in pixel-centre indices. Ray encoder samples pixel corners + 0.5.
    k=[K[0,0]/w,K[1,1]/h,(K[0,2]+.5)/w,(K[1,2]+.5)/h]
    return np.column_stack((np.tile(k,(len(r),1)),rt.reshape(len(r),12))).astype('f')
def select(frames,poses,base):
    if len(frames)!=len(poses) or len(frames) not in (61,121):raise ValueError('decode every internal frame first')
    idx=np.arange(0,len(frames),(len(frames)-1)//60)
    if len(idx)!=61 or not np.array_equal(poses[idx],base):raise ValueError('camera path drift')
    return frames[idx],idx
