"""Small CPU positive/negative checks for the new independent state boundary."""
import copy
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_miniworld_image_auxiliary_training import equal_tree,verify_optimizer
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


if __name__=="__main__":
    torch.set_num_threads(2);unittest.main(verbosity=2)
