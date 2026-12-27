"""Recheck stored correspondences with CPU tensors and source frames, no GPU."""
import unittest
from collections import Counter
from .supervision import np, torch, MEM, LABELS, read, sha, loss, matches

class Supervision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.rows=read(LABELS/'index.json')['windows']
        cls.index={r['key']:r for r in read(MEM/'data/index.json')}

    def test_inputs_and_pair_bounds(self):
        self.assertEqual(self.rows.keys(), self.index.keys())
        splits=Counter()
        for key,stats in self.rows.items():
            rec=self.index[key]
            self.assertEqual(rec['split'],'train')
            path=LABELS/(key+'.json')
            self.assertEqual(stats['sha256'],sha(path))
            d=read(path)
            side='dev' if rec['day'] in ('2018-11-16','2018-07-11') else 'train'
            splits[side+'_windows']+=1
            self.assertEqual(d['target_sha256'],rec['target_sha256'])
            self.assertEqual(d['packet_sha256'],rec['sha256'])
            self.assertEqual(d['boxes_sha256'],sha(MEM/'vehicles'/(key+'.json')))
            self.assertEqual(len(d['proof']),len(d['vehicle']))
            targets=set()
            sources=set()
            boxes=read(MEM/'vehicles'/(key+'.json'))['detections']
            for (t,i,j,n,iou),e in zip(d['proof'],d['vehicle'],strict=True):
                self.assertGreaterEqual(n,2)
                self.assertGreaterEqual(iou,.35)
                self.assertNotIn((t,i),sources)
                self.assertNotIn((t,j),targets)
                sources.add((t,i))
                targets.add((t,j))
                self.assertEqual(t,e[0])
                self.assertEqual(e[1:5],np.rint(boxes[t-1][i]['xyxy']).tolist())
                self.assertEqual(e[5:9],np.rint(boxes[t][j]['xyxy']).tolist())
            for label,metric in [('vehicle','identity_pairs'),('landmark','landmark_pairs')]:
                self.assertEqual(stats[metric],len(d[label]))
                splits[side+'_'+label]+=len(d[label])
                splits[side+'_'+label+'_windows']+=int(bool(d[label]))
                for e in d[label]:
                    self.assertTrue(1<=e[0]<=7)
                    self.assertNotEqual(e[5:9],e[9:13])
                    for pos in (1,5,9):
                        x,y,r,b=e[pos:pos+4]
                        self.assertTrue(0<=x<r<=448 and 0<=y<b<=256)
        self.assertEqual((splits['train_windows'],splits['dev_windows']),(26,6))
        print(dict(splits))

    def test_real_patch_control(self):
        # Independent resampling of grayscale crops, without OpenCV or grid indexing.
        from PIL import Image
        from collections import defaultdict
        errors=defaultdict(list)
        for k in self.rows:
            labels=read(LABELS/(k+'.json'))
            split='dev' if labels['day'] in ('2018-11-16','2018-07-11') else 'train'
            with np.load(MEM/'data'/(k+'.npz'),allow_pickle=False) as packet:
                frames=[Image.fromarray(x).convert('L') for x in packet['target']]
            for kind in ('landmark','vehicle'):
                for pair in labels[kind]:
                    i=pair[0]
                    def crop(j):
                        src=frames[i+(j!=1)].crop(pair[j:j+4])
                        return np.asarray(src.resize((19,19),Image.Resampling.BILINEAR),dtype=float)
                    a,b,c=map(crop,(1,5,9))
                    errors[split,kind].append((abs(a-b).mean(),abs(a-c).mean()))
        for key,vals in errors.items():
            actual,offset=np.asarray(vals).T
            self.assertLess(actual.mean(),offset.mean())
            print(key,'paired wins vs shifted',int((actual<offset).sum()),'/',len(actual),
                  'mean gray MAE 0-255',round(actual.mean(),3),round(offset.mean(),3))

    def test_true_and_displaced_targets(self):
        # Real clips, including cases with no reliable vehicle match.
        for key,stats in self.rows.items():
            with np.load(MEM/'data'/(key+'.npz'),allow_pickle=False) as packet:
                real=torch.tensor(packet['target']).permute(0,3,1,2).float()/127.5-1.
            identity,landmarks,_=loss(real,real,key)
            self.assertEqual((float(identity),float(landmarks)),(0.,0.))
            real.requires_grad_(True)
            shifted=real.detach().roll(7,dims=3).requires_grad_(True)
            u,v,info=loss(shifted,real,key)
            self.assertEqual((u>0).item(),bool(stats['identity_pairs']))
            self.assertEqual((v>0).item(),bool(stats['landmark_pairs']))
            self.assertEqual(info,{k:stats[k] for k in info})
            (u+v).backward()
            self.assertIsNone(real.grad)
            self.assertTrue(torch.isfinite(shifted.grad).all())
            self.assertEqual(shifted.grad[0].abs().sum().item(),0.)
            self.assertGreater(shifted.grad[1:].abs().sum().item(),0.)

    def test_split_merge_exclusion(self):
        a=[1,1,15,16]
        pts=np.array([[5.,5.],[7.,6.]])
        both=np.array([True,True])
        own=np.array([0,0])
        self.assertEqual(matches([a],[a],pts,pts,own,both),[(0,0,2,1.)])
        self.assertEqual(matches([a],[a,a],pts,pts,own,both),[])
        twice=np.tile(pts,(2,1))
        self.assertEqual(matches([a,a],[a],twice,twice,np.array([0,0,1,1]),np.tile(both,2)),[])

    def test_unknown_key_rejected(self):
        blank=torch.zeros((9,3,256,448))
        with self.assertRaises(KeyError):loss(blank,blank,'curve-05')

if __name__=='__main__':
    unittest.main()
