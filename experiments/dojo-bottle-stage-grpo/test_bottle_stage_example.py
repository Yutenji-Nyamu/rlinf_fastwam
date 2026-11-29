"""Hand-built example runnable from the repository with PYTHONPATH=."""
import torch
from rlinf.algorithms.registry import calculate_adv_and_returns


def test_stage_credit():
    # All eight pass stage 1, four pass stage 2, two pass stage 3, one finishes.
    x = torch.zeros(4, 8, 2)
    x[0, :, 1] = .10
    x[1, :4, 0] = .15
    x[2, :2, 0] = .15
    x[3, :1, 0] = .60
    valid = torch.ones(4, 8, 1, dtype=torch.bool)
    adv = calculate_adv_and_returns(task_type="embodied", adv_type="grpo", advantage_mode="bottle_stages",
                                    rewards=x,loss_mask=valid,group_size=8)["advantages"][...,0]
    assert (adv[0]==0).all()
    assert (adv[1,:4]>0).all() and (adv[1,4:]<0).all()
    assert (adv[2,:2]>0).all() and (adv[2,2:4]<0).all()
    assert adv[3,0]>0 and adv[3,1]<0
    assert torch.allclose(adv[3,:2], torch.tensor([2**-.5,-2**-.5]),atol=2e-6)


if __name__=="__main__":
    test_stage_credit()
    print("Synthetic four-stage example passed")
