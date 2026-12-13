"""Replay the production one-shot switch against the full reference split."""
import sys
from pathlib import Path
import numpy as np
from cabinet_regrasp_teacher import WORK, BASE, BANK, CANDIDATES, B, read, save
sys.path.insert(0,str(B/'inference'))
from cabinet_regrasp_slots import RecoveryRoute


def audit():
    table=read(BANK)
    active,off,other,success=[],[],[],[]
    sweep={str(cm):dict(success=0,failed=0) for cm in range(1,7)}
    falls=[]
    for seed in table["seeds"]:
        src=BASE/f"seed-{seed}"
        init=read(src/"initial.json")
        ok=read(src/"result.json")["native_success"]
        router=RecoveryRoute(*init["xyz"])
        with np.load(src/"scorer.npz") as d:
            m=d["step_xyz_tcp_grip_qpos"]
        with np.load(WORK.parent.parent/"cabinet-cpu45/slot1-final"/f"{seed}.npz") as d:
            assert np.max(d["error"])==0
            mask=d["mask"][:,0,0]
        assert len(mask)==len(m)
        # First closure is inclusive, as in FirstFault.update. Compare latency
        # separately from reachability at the following policy boundary.
        obj=np.asarray(init["xyz"][0])
        closing=np.flatnonzero(m[:,13]<=.5)
        limit=int(closing[0])+1 if len(closing) else len(m)
        displacement=np.linalg.norm(m[:limit,1:3]-obj[:2],axis=1)
        for cm,bucket in sweep.items():
            bucket["success" if ok else "failed"]+=int(np.any(displacement>=int(cm)/100))
        for t,row in enumerate(m,1):
            change=router.observe(t,row[1:4],row[4:7],row[7:10],row[13],mask[t-1]==3)
            if router.events:
                assert change==router.active
                break
        if ok:
            success.append(seed)
            assert not router.active
        elif router.active:
            active.append(dict(seed=seed,**router.events[0]))
        elif router.events:
            off.append(seed)
            falls.append(dict(seed=seed,asset=table["by_seed"][str(seed)]["episode_info"]["{A}"],
                              touch=int(np.flatnonzero(mask>0)[0])+1,alert=router.events[0]['at'],
                              below_table=int(np.flatnonzero(m[:,3]<obj[2]-.1)[0])+1,boundary=t))
        else:
            other.append(seed)
    assert {r["seed"] for r in active}==set(CANDIDATES)
    assert len(success)==173 and len(other)==8 and len(off)==3
    report=dict(protocol=table["sha256"],original_success=len(success),new_switches_on_success=0,
                entry=active,off_table=off,other_failures=other,
                preclose_displacement_cm=sweep,fall_timing=falls)
    save(WORK/"gate-audit.json",report)
    print(report)


if __name__=="__main__":audit()
