"""Check native RPC batch order and the production four-stage gradient input."""
import json
from pathlib import Path
import sys

import numpy as np
from native_shards import parts, widths_for, merge_reset, merge_step


def main():
    rng = np.random.default_rng(136)
    ids = np.repeat([0, 2, 9, 11], 8).tolist()
    states = np.repeat(rng.standard_normal((4,14)),8,axis=0)
    # Distinguishable individual actions expose any accidental lane swaps within a group.
    actions = rng.standard_normal((32,50,14)).astype("f")
    reward = np.zeros((32,50),dtype="f")
    reward[np.arange(32),np.arange(32)]=.25
    term=np.zeros_like(reward,dtype=bool)
    term[np.arange(0,32,2),np.arange(0,32,2)]=True
    checked = []
    for n in (2,4,5,6,8):
        widths=widths_for(32,n)
        requests=parts({"op":"reset","mode":"train","layout_ids":ids,"group_size":8},widths)
        steps=parts({"op":"step","actions":actions},widths)
        assert np.array_equal(np.concatenate([x["actions"] for x in steps]),actions)
        r=[]; v=[]
        for i,m in enumerate(requests):
            width=widths[i];sl=slice(sum(widths[:i]),sum(widths[:i+1]))
            local=m["layout_ids"]
            obs=dict(states=states[sl],main_images=np.arange(32,dtype="u1")[sl,None,None,None],
                     wrist_images=np.arange(32,dtype="u1")[sl,None,None,None,None],extra_view_images=None,task_descriptions=[str(x) for x in local])
            r.append(dict(obs=obs,audit=dict(layout_ids=local,layouts=local,registered_success_conditions=[1]*width,physical_reset_replacements=[])))
            v.append(dict(obs=obs,rewards=reward[sl],terminations=term[sl],truncations=~term[sl],
                          counts=np.arange(32)[sl],success=term[sl].any(-1),trial_seconds=i+1,trial_profile={}))
        reset,retry=merge_reset(r,8,ids)
        assert retry is None and reset["audit"]["layout_ids"]==ids and reset["audit"]["group_state_max_abs"]==0
        merged=merge_step(v)
        for k,expected in (("rewards",reward),("terminations",term),("truncations",~term),("counts",np.arange(32))):
            assert np.array_equal(merged[k],expected)
        assert np.array_equal(merged["obs"]["states"],states)
        if n==8:
            r[1]["audit"]["layout_ids"]=[44]*4
            _,retry=merge_reset(r,8,ids)
            assert retry==[44]*8+ids[8:]
        checked.append(n)
    print(json.dumps(dict(processes=checked,lanes=32,group_size=8,ordered_actions_and_masks=True,coordinated_cross_shard_retry=True)))

if __name__=="__main__":
    main()
