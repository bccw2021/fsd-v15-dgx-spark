"""OpenCV camera-to-world samples, packed as normalized intrinsics plus row-major [R|t]."""
import numpy as np
PATHS=('orbit_left','orbit_right','pan_left','pan_right')
UNITS_PER_METRE = .01


def cutoff_speed(observations):
    """The source loader checks CAN timestamps. Never extrapolate an untracked still."""
    speeds = np.asarray(observations.get("speeds"), dtype=np.float64)
    times = np.asarray(observations["times"], dtype=np.float64)
    if (speeds.ndim != 1 or not speeds.size or speeds.shape != times.shape
            or not np.isfinite(speeds).all() or (speeds < 0).any() or speeds[-1] > 70
            or not np.isfinite(times).all() or (np.diff(times) <= 0).any()):
        raise ValueError("直行需要与输入帧配对的有效 CAN 车速。")
    return float(speeds[-1])


def path(name,n,*,speed_mps=None):
    if name == 'straight':
        if (n not in (9,61,121) or speed_mps is None or
                not np.isfinite(speed_mps) or speed_mps < 0):
            raise ValueError("直行需要有效的截止车速和帧数。")
        # OpenCV camera-to-world. 121 views double density without doubling travel.
        seconds = np.arange(n, dtype=np.float64) / (20 if n == 121 else 10)
        p = np.tile(np.eye(4), (n,1,1))
        p[:,2,3] = speed_mps * seconds * UNITS_PER_METRE
        return p
    if name not in PATHS or n not in (9,61,121):raise ValueError((name,n))
    orbit=name.startswith('orbit')
    # One integer time axis makes corresponding poses bit-identical across densities.
    # n=9 (0.8 s) samples the same 121-step axis at 0,15,...,120, so the endpoint
    # pose matches the 61-frame path exactly.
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
    if len(frames)!=len(poses) or len(frames) not in (9,61,121):raise ValueError('decode every internal frame first')
    if len(frames)==9:
        # The 0.8 s shot is already at the output rate: no subsampling.
        if not np.array_equal(poses,base):raise ValueError('camera path drift')
        return frames,np.arange(9)
    idx=np.arange(0,len(frames),(len(frames)-1)//60)
    if len(idx)!=61 or not np.array_equal(poses[idx],base):raise ValueError('camera path drift')
    return frames[idx],idx
