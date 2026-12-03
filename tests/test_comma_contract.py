"""Geometry and causal indexing checks for the separate comma pilot."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_comma_pilot import camera_from_ecef, latest_past, build_windows, select_segments


class Contract(unittest.TestCase):
    def test_expansion_preserves_validation_and_features(self):
        from copy import deepcopy
        from train_comma_pilot import validate_expansion
        previous={'encoder':{'weights_sha256':'abc'},'segments':[{'key':'a','features_sha256':'x','rgb_sha256':'y','split':'val','route':'r'}],
                  'windows':[{'token':'a:1','split':'val','target':[[1,2]]}]}
        expanded=deepcopy(previous)
        expanded['windows'].append({'token':'b:1','split':'train'})
        self.assertEqual(validate_expansion(previous,expanded),['a:1'])
        expanded['windows'][0]['split']='train'
        with self.assertRaisesRegex(ValueError,'prior window'):validate_expansion(previous,expanded)
        expanded=deepcopy(previous);expanded['segments'][0]['features_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'features'):validate_expansion(previous,expanded)

    def test_all_segments_keep_route_and_day_split(self):
        import tempfile
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'raw_data').mkdir()
            with zipfile.ZipFile(root/'raw_data/Chunk_1.zip','w') as z:
                for day in range(1,29):
                    for route_id in ['a','b']:
                        for segment in range(2):
                            z.writestr(f'Chunk_1/{route_id}|2018-01-{day:02d}--00-00-00/{segment}/video.hevc',b'')
            pilot,split=select_segments(root,2,2,17)
            full,full_split=select_segments(root,2,2,17,all_segments=True)
            self.assertEqual(len(full),112)
            self.assertEqual(split,full_split)
            self.assertTrue({x['folder'] for x in pilot}<={x['folder'] for x in full})
            groups={}
            for e in full:
                day=e['route'].split('|')[1][:10]
                self.assertEqual(groups.setdefault(day,e['split']),e['split'])

    def test_rotation_and_left_axis(self):
        q = np.array([2**-.5,0,0,2**-.5])
        r = camera_from_ecef(q)
        np.testing.assert_allclose(r @ [0,10,0],[10,0,0],atol=1e-12)
        np.testing.assert_allclose((r @ [-2,10,0])[:2]*[1,-1],[10,-2],atol=1e-12)
        np.testing.assert_allclose(r @ r.T,np.eye(3),atol=1e-12)

    def test_can_only_past_and_fresh(self):
        values, valid, source = latest_past([1.,1.05,2.],[10.,11.,20.], [.9,1.,1.04,1.2,2.])
        np.testing.assert_array_equal(valid,[False,True,True,False,True])
        np.testing.assert_array_equal(values[valid],[10.,10.,20.])
        self.assertTrue(np.all(source[valid] <= np.array([.9,1.,1.04,1.2,2.])[valid]))

    def test_window_horizon_gap_and_no_future_inputs(self):
        t=np.arange(140)*.05
        p=np.column_stack([10*t, -t, np.zeros_like(t)])
        q=np.tile([1,0,0,0],(len(t),1))
        selected=np.arange(0,len(t),10)
        speed=np.full(len(selected),10.)
        windows,_=build_windows(t,p,q,selected,speed,np.ones(len(selected),bool),t[selected])
        w=windows[0]
        np.testing.assert_allclose(w['target_xy_m'],np.arange(1,9)[:,None]*[5,.5])
        np.testing.assert_allclose(w['future_dt_s'],np.arange(1,9)*.5)
        self.assertEqual(w['history'],[0,1,2,3])
        self.assertLess(max(w['history_timestamp_s']),t[w['future_indices'][0]])
        t[60:]+=.3
        bad,reasons=build_windows(t,p,q,selected,speed,np.ones(len(selected),bool),t[selected])
        self.assertFalse(bad)
        self.assertGreater(reasons['sample_gap'],0)

    def test_model_gradients_and_checkpoint_resume(self):
        import tempfile
        import torch
        from train_comma_pilot import TemporalPlanner, loss_fn
        torch.manual_seed(17)
        model=TemporalPlanner(16)
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
        features=torch.randn(2,4,16)
        speed=torch.full((2,4),10.)
        dt=torch.tensor([[-1.5,-1.,-.5,0.]]).expand(2,-1)
        target=torch.zeros(2,8,2)
        target[:,:,0]=torch.arange(1,9)*5.
        target[:,:,1]=torch.arange(1,9)*.1
        before=model.project[1].weight.detach().clone()
        loss_fn(*model(features,speed,dt),target).backward()
        optimizer.step()
        self.assertFalse(torch.equal(before,model.project[1].weight))
        self.assertEqual(model(features,speed,dt)[0].shape,(2,3,8,2))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.pt'
            torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict()},path)
            state=torch.load(path,weights_only=True)
            resumed=TemporalPlanner(16)
            resumed.load_state_dict(state['model'])
            opt2=torch.optim.AdamW(resumed.parameters(),lr=1e-3)
            opt2.load_state_dict(state['optimizer'])
            for m,opt in [(model,optimizer),(resumed,opt2)]:
                opt.zero_grad(set_to_none=True)
                loss_fn(*m(features,speed,dt),target).backward();opt.step()
            for a,b in zip(model.parameters(),resumed.parameters()):
                torch.testing.assert_close(a,b)


if __name__=='__main__':
    unittest.main()
