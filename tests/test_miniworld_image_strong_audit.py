"""Small CPU positive/negative checks for the new independent state boundary."""
import copy
import json
import tempfile
import numpy as np
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_miniworld_image_strong_training import equal_tree,verify_optimizer,verify_selection
from audit_miniworld_image_strong_evaluation import independent_weak_differences
from train_miniworld_image_strong import weight_decision
from summarize_miniworld_expanded import route_bootstrap
from miniworld_runtime import ROOT, sha256
from audit_miniworld_lora_common import Checks


class StateAuditTests(unittest.TestCase):
    def fixture(self):
        params=[torch.nn.Parameter(torch.ones(2)) for _ in range(118)]
        optimizer=torch.optim.AdamW([{"params":params[:6],"name":"uve","lr":1e-4},
                                    {"params":params[6:],"name":"attention_lora","lr":5e-5}])
        for p in params:p.grad=torch.ones_like(p)
        optimizer.step();state=optimizer.state_dict()
        for value in state["state"].values():value["step"]=torch.tensor(2048.)
        return params,state,copy.deepcopy(state["param_groups"])

    def test_complete118_state_restores_on_cpu(self):
        p,state,groups=self.fixture();check=Checks()
        verify_optimizer(state,groups,p,2048,check)
        self.assertGreater(check.count,500)

    def test_moment_count_finiteness_shape_precision_counter_and_groups(self):
        for corruption in ("missing","nan","shape","dtype","counter","group","negative"):
            with self.subTest(corruption=corruption):
                p,state,groups=self.fixture()
                if corruption=="missing":del state["state"][117]
                elif corruption=="nan":state["state"][0]["exp_avg"][0]=float("nan")
                elif corruption=="shape":state["state"][0]["exp_avg"]=torch.zeros(3)
                elif corruption=="dtype":state["state"][0]["exp_avg"]=state["state"][0]["exp_avg"].double()
                elif corruption=="counter":state["state"][0]["step"]=torch.tensor(1024.)
                elif corruption=="group":state["param_groups"][0]["lr"]=.1
                else:state["state"][0]["exp_avg_sq"][0]=-1
                with self.assertRaises(AssertionError):verify_optimizer(state,groups,p,2048,Checks())

    def test_nested_initial_state_exact_and_rng_change_rejected(self):
        initial={"adapter":{"w":torch.tensor([1.])},"rng":(3,[1,2,3],None)}
        equal_tree(initial,copy.deepcopy(initial),Checks(),"initial")
        for altered in ({"adapter":{"w":torch.tensor([2.])},"rng":initial["rng"]},
                        {"adapter":initial["adapter"],"rng":(3,[1,2,4],None)}):
            with self.assertRaises(AssertionError):equal_tree(initial,altered,Checks(),"initial")


class StrongAuditTests(unittest.TestCase):
    def test_real_selection_matches_frozen_decision_without_cuda(self):
        data=ROOT/"runs/miniworld-optimize-20261207"
        decision=weight_decision(data);check=Checks()
        self.assertEqual(verify_selection(decision,data,check),decision)
        self.assertFalse(torch.cuda.is_initialized())

    def test_selection_rejects_byte_drift_scope_weights_or_preregistration(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            source=ROOT/"runs/miniworld-optimize-20261207/image-supervision-decision-2048.json"
            choice=json.loads(source.read_text())
            evidence={}
            for name in choice["evidence"]:
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b"bound")
                evidence[name]=sha256(path)
            choice["evidence"]=evidence
            path=root/source.name;path.write_text(json.dumps(choice))
            decision=weight_decision(root);verify_selection(decision,root,Checks())
            for key,value in (("sha256","bad"),("rgb_weight",.05),("perceptual_weight",.1),
                              ("classification","preregistered"),("global_update_interval",[2048,3072])):
                changed=copy.deepcopy(decision);changed[key]=value
                with self.subTest(key=key),self.assertRaises(AssertionError):verify_selection(changed,root,Checks())
            (root/next(iter(evidence))).write_bytes(b"altered")
            with self.assertRaises(AssertionError):verify_selection(decision,root,Checks())

    def fixture_comparison(self):
        current={};previous={};saved={}
        for route in range(4):
            for window in range(8):
                sid=f"r{route}-{window}"
                previous[sid]={"route":str(route),"lpips":.15,"ssim":.8,"psnr_db":25.}
                current[sid]={"route":str(route),"lpips":.15-.001*(route+1),"ssim":.8+.0003*route,"psnr_db":25.+.2*route}
        for metric in ("lpips","ssim","psnr_db"):
            delta={str(r):float(np.mean([current[s][metric]-previous[s][metric] for s in current if current[s]["route"]==str(r)])) for r in range(4)}
            saved[metric]={**route_bootstrap(list(delta.values()),samples=10000,seed=17),"per_route":delta}
        return current,previous,saved

    def test_independent_route_ci_recomputes_and_rejects_changed_rows_seed_or_ci(self):
        current,previous,saved=self.fixture_comparison()
        result=independent_weak_differences(current,previous,saved,Checks())
        self.assertAlmostEqual(result["lpips"]["route_equal_mean"],-.0025)
        for kind in ("row","route","seed","ci","missing"):
            a,b,c=copy.deepcopy((current,previous,saved))
            if kind=="row":a["r0-0"]["lpips"]+=.1
            elif kind=="route":b["r0-0"]["route"]="1"
            elif kind=="seed":c["lpips"]["bootstrap_seed"]=18
            elif kind=="ci":c["lpips"]["route_bootstrap_95pct"][0]=.9
            else:del a["r0-0"]
            with self.subTest(kind=kind),self.assertRaises(AssertionError):independent_weak_differences(a,b,c,Checks())

if __name__=="__main__":
    torch.set_num_threads(2);unittest.main(verbosity=2)
