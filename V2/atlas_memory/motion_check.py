"""Independent CPU readback. Uses Rodrigues rotations and FFmpeg CLI for image samples."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import unittest
import numpy as np
from .motion import OUT, ROOT, TARGETS, valid_time, compare, relative, cv2, read, sha
from scripts.prepare_comma_pilot import camera_from_ecef

class MotionTests(unittest.TestCase):
    def test_pose_sign_and_reference(self):
        basis=np.stack([camera_from_ecef(q) for q in ([1,0,0,0],[2**-.5,0,0,2**-.5])])
        t=relative(np.array([[1.,2.,3.],[6.,4.,2.]]),basis,np.arange(2))
        np.testing.assert_allclose(t[0],np.eye(4),atol=1e-12)
        np.testing.assert_allclose(t[1,:3,3],[2.,-1.,5.],atol=1e-12)
        np.testing.assert_allclose(t[1,:3,2],[1.,0.,0.],atol=1e-12)

    def test_timing(self):
        t=np.arange(121)/20.
        ids=np.arange(0,121,2)
        self.assertTrue(valid_time(t,ids))
        self.assertFalse(valid_time(t[:-1],ids))
        t[51]+=.04
        self.assertFalse(valid_time(t,ids))
        self.assertFalse(valid_time(np.arange(121)*.0503,ids))

    def test_orbit_geometry_and_full_path(self):
        for side,sign in [('left',-1),('right',1)]:
            request=TARGETS[side]
            T=request.copy();T[:,:3,3]*=100.
            self.assertTrue(compare(T,request)['match'])
            np.testing.assert_allclose(T[-1,:3,3],[sign*50*np.sqrt(3),0,50],atol=1e-12)
            # Optical axis points at a fixed point at 100 m under the legacy conversion.
            np.testing.assert_allclose(T[:,:3,3]+100*T[:,:3,2],np.tile([0,0,100.],(61,1)),atol=1e-12)
            T[10,0,3]+=1.1
            self.assertFalse(compare(T,request)['match'])

    def test_quaternion_sign(self):
        q=np.array([.5,-.5,.5,.5])
        np.testing.assert_allclose(camera_from_ecef(q),camera_from_ecef(-q))


def axis(q):
    v=q[1:]
    n=np.linalg.norm(v)
    return cv2.Rodrigues(v*(2*np.arctan2(n,q[0])/max(n,1e-15)))[0]


def verify(args):
    raw,r=args
    folder=raw/r['folder'];a=r['cutoff_id'];key=r['key']
    # Match the official record, not the manifest's derived transforms.
    t,x,q=[np.load(folder/'global_pose'/('frame_'+f)) for f in ('times','positions','orientations')]
    t=t.ravel()
    frame0=axis(q[a])
    Y,X=np.indices((256,448),dtype=np.float64)
    scale=910.*np.tan(np.deg2rad(19.))/224.
    map_x=((X-223.5)*scale+582).astype('f')
    map_y=((Y-127.5)*scale+437).astype('f')
    # Use a separate decoder connection, choose by original frame index, independently map pixels.
    sel='+'.join('eq(n\\,'+str(a+j)+')' for j in (0,2,120))
    cmd=['ffmpeg','-v','error','-threads','1','-filter_threads','1','-f','hevc','-i',str(folder/'video.hevc'),
         '-vf','select='+sel,'-fps_mode','passthrough','-frames:v','3','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    decoded=np.frombuffer(subprocess.check_output(cmd),np.uint8).reshape(3,874,1164,3)
    images=np.stack([cv2.remap(frame,map_x,map_y,cv2.INTER_LINEAR) for frame in decoded])
    with np.load(ROOT/r['input_file']) as inputs,np.load(OUT/r['target_file']) as labels:
        assert labels['target_rgb'].shape==(60,256,448,3) and 'target_rgb' not in inputs.files
        assert inputs['ids'].max()==a and labels['target_ids'].min()>a
        np.testing.assert_array_equal(labels['target_ids'],np.arange(a+2,a+121,2))
        np.testing.assert_array_equal(labels['time_s'],t[labels['target_ids']])
        np.testing.assert_array_equal(labels['delta_s'],labels['time_s']-t[a])
        np.testing.assert_allclose(labels['timing_error_ms'],(labels['time_s']-t[a]-np.arange(1,61)/10)*1000)
        targets=labels['target_rgb'];T=labels['c2w_m'];flu=labels['center_flu_m']
        delta=np.abs(np.stack([inputs['rgb'][-1],targets[0],targets[-1]]).astype(int)-images)
        # Different FFmpeg builds can round color conversion differently.
        assert delta.mean()<1. and np.percentile(delta,99)<=3
        angles=[];errors=[]
        for j,i in enumerate(labels['target_ids']):
            # Device columns in ECEF. Select right/down/forward by explicit column permutation.
            c0=frame0[:,[1,2,0]];ci=axis(q[i])[:,[1,2,0]]
            angle=np.max(np.abs(c0.T@ci-T[j,:3,:3]))
            angles.append(angle)
            e=np.max(np.abs(c0@T[j,:3,3]+x[a]-x[i]))
            errors.append(e)
            expected=(frame0.T@(x[i]-x[a]))*np.array([1,-1,-1])
            np.testing.assert_allclose(flu[j],expected,atol=1e-8,rtol=0)
        assert max(angles)<1e-10 and max(errors)<1e-8
        # Recheck every possible start independent of the standard scan.
        basis=np.stack([axis(o)[:,[1,2,0]] for o in q])
        assert r['scan']['valid']==len(t)-120
        for side,sign in [('left',-1),('right',1)]:
            end=cv2.Rodrigues(np.array([0.,-sign*np.pi/3,0.]))[0]
            predicted=basis[:-120]@end
            trace=(predicted*basis[120:]).sum((1,2))
            angle=np.rad2deg(np.arccos(np.clip((trace-1)*.5,-1.,1.)))
            predicted_x=x[:-120]+basis[:-120]@np.array([sign*50*np.sqrt(3),0.,50.])
            distance=np.linalg.norm(x[120:]-predicted_x,axis=1)
            assert abs(angle.min()-r['scan'][side]['best_angle_deg'])<1e-8
            assert abs(distance.min()-r['scan'][side]['best_distance_m'])<1e-7
            assert not np.any((angle<=3)&(distance<=1))
    return dict(key=key,poses=60,raw_ids=[a,a+2,a+120],max_rotation_component=float(max(angles)),
                max_ecef_m=float(max(errors)),rgb_mae=float(delta.mean()),rgb_max=int(delta.max()),
                rgb_p99=float(np.percentile(delta,99)))


def main():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(MotionTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise RuntimeError('unit tests failed')
    data=read(OUT/'manifest.json')
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(verify,[(Path(data['raw_root']),r) for r in data['rows']]))
    out=dict(rows=rows,checked_images=3*len(rows),checked_poses=60*len(rows),tests=result.testsRun,
             ffmpeg=subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0],
             script_sha=sha(Path(__file__)),manifest_sha=sha(OUT/'manifest.json'))
    file=OUT/'audit.json'
    if not file.exists():file.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    assert out==read(file)
    print('PASS',len(rows),'routes',out['checked_images'],'images',out['checked_poses'],'poses',
          'max pixel difference',max(r['rgb_max'] for r in rows))
if __name__=='__main__':main()
