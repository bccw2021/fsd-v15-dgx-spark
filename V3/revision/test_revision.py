import unittest
import numpy as np
import torch

from V3.common import read,digest,sha
from .paths import OLD,RUN
from .fast import fixed_conditions
from .second import spec


class StaticReuse(unittest.TestCase):
    def test_cache_lifetime(self):
        # Open a new context for each invocation, including after a forward error.
        from types import SimpleNamespace as Holder
        nn=torch.nn.Identity
        block=Holder(cross_attn=Holder(k=nn(),v=nn(),k_img=nn(),v_img=nn()),
                     self_attn=Holder(rope_phase_qk=nn(),rope_phase_vo=nn()))
        network=Holder(control_adapter=nn(),text_embedding=nn(),img_emb=nn(),
                       rel_pose_embedding=nn(),blocks=[block])
        x=torch.tensor([.5])
        layer=network.control_adapter
        with self.assertRaisesRegex(RuntimeError,'planned'):
            with fixed_conditions(network) as cache:
                self.assertIs(layer(x),x)
                self.assertIs(layer(x),x)
                self.assertEqual(len(cache),1)
                raise RuntimeError('planned')
        self.assertEqual(len(cache),0)
        y=x+1
        with fixed_conditions(network):
            self.assertIs(layer(y),y)
        self.assertIs(layer(x),x)

    def test_original_render_hashes(self):
        for key in ('tr2','curve-04'):
            a=RUN/'warmup'/key
            b=OLD/key
            self.assertEqual(sha(a/'rgb.npy'),sha(b/'rgb.npy'))
            old,new=(read(x/'result.json') for x in (b,a))
            for k in ('clip_sha256','source_sha256','latent_sha256','noise_sha256','camera_hashes'):
                self.assertEqual(old['trace'][k],new['trace'][k])
            self.assertEqual(new['trace']['method']['static_modules'],184)

    def test_weight_binding(self):
        m=read(OLD/'model.json')['engine']
        self.assertEqual(m['checkpoint'],'onpolicy_epoch_5.safetensors')
        self.assertEqual(read(RUN/'stage2.json'),spec())
        self.assertNotEqual(spec()['name'],m['checkpoint'])

    def test_control_separation(self):
        for case in read(RUN/'diagnostic.json')['rows']:
            d=RUN/'reshoot'/case['key']/str(case['delta'])
            self.assertFalse((d/'rgb.npy').exists())
            raw=read(d/'diagnostic.json')
            self.assertTrue(raw['noncausal'])
            self.assertEqual(raw['rgb'],digest(np.load(d/'render.npy')))
            a=np.asarray(raw['source'])
            b=np.asarray(raw['target'])
            np.testing.assert_array_equal(a[:,:3,3],b[:,:3,3])
            relative=np.linalg.solve(a,b)
            ang=np.degrees(np.arctan2(relative[:,0,2],relative[:,2,2]))
            np.testing.assert_allclose(ang,np.linspace(0,case['delta'],9),atol=1e-5)
