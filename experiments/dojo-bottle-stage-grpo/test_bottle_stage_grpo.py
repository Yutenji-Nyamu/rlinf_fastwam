"""Check the production environment encoding and actor route on real prior trajectories."""
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from rlinf.algorithms.registry import calculate_adv_and_returns
from rlinf.algorithms.bottle_stages import stage_advantages
from tools.dojo_grpo.bottle_progress import BottleProgress


def run():
    groups = json.loads(gzip.decompress(Path(sys.argv[1]).read_bytes()))
    h, t = 50, 14
    mixed = torch.zeros(4, dtype=torch.int64)
    valid_chunks = torch.zeros(4, dtype=torch.int64)
    for group in groups:
        x = torch.zeros(t, 8, h)
        mask = torch.zeros(t, 8, 1, dtype=torch.bool)
        credit = torch.zeros(t, 8)
        eligibility = [[] for _ in range(4)]
        for i, (length, one, two, three, win, official) in enumerate(group):
            stop = [one,two,three,length if win else -1]
            mask[:math.ceil(length/h),i] = True
            for k,(end,increment) in enumerate(zip(stop,[.10,.15,.15,.60])):
                if end > 0:
                    x[(end-1)//h,i,(end-1)%h] += increment
                before = 0 if k==0 else stop[k-1]
                if before < 0:
                    continue
                left, right = math.ceil(before/h), math.ceil((end if end>0 else length)/h)
                if left < right:
                    eligibility[k].append((i,left,right,int(end>0)))
                    valid_chunks[k] += right-left
            assert abs(x[:,i].sum().item() - official/100) < 1e-5
        for k, members in enumerate(eligibility):
            ys = [y for _,_,_,y in members]
            if len(set(ys)) < 2:
                continue
            for i,l,r,y in members:
                credit[l:r,i] = (y-np.mean(ys))/(np.std(ys,ddof=1)+1e-6)
        out, flags = stage_advantages(x,mask,8)
        torch.testing.assert_close(out[...,0], credit)
        assert not out[~mask].any()
        mixed += flags
    assert mixed.tolist() == [63,204,349,286]
    assert valid_chunks.tolist() == [11510,13264,13055,8385]
    # Actual raw scoring method. A fourth bottle alone gives .40; arms home complete it.
    p = BottleProgress(3)
    total = np.zeros(3)
    counters = ([1,0,0],[1,2,0],[3,2,4],[4,3,4],[4,3,4])
    for i,c in enumerate(counters):
        d = p.advance(c, np.array([i==4,False,False]), np.ones(3,dtype=bool),
                      np.full(3,i+1), stage_credit=True)
        total += d
    np.testing.assert_allclose(total, [1,.4,.4],atol=1e-6)
    np.testing.assert_array_equal(p.advance([4,4,4], np.ones(3,dtype=bool),
                       np.zeros(3,dtype=bool), np.full(3,6),stage_credit=True),0)
    routed = calculate_adv_and_returns(task_type="embodied", adv_type="grpo",advantage_mode="bottle_stages",
                                      rewards=x,loss_mask=mask,group_size=8)
    torch.testing.assert_close(routed["advantages"],out)
    # Real scalar autograd checks the signs of PPO's normal, unclipped ratio at policy equality.
    delta_logp = torch.zeros_like(out,requires_grad=True)
    loss = -(delta_logp.exp() * routed["advantages"])[mask].mean()
    loss.backward()
    torch.testing.assert_close(delta_logp.grad, -out/mask.sum())
    return {"replayed_episodes":len(groups)*8,"groups":len(groups),"mixed_groups":mixed.tolist(),
            "valid_chunks":valid_chunks.tolist(),"official_return_matches":True,"registry_and_gradient":True}
if __name__ == "__main__":
    print(json.dumps(run()))
