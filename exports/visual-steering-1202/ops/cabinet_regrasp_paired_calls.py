"""Paired policy calls and pre-close motion in the archived 192 drawer trials."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np


def read(f):
    return json.loads(f.read_bytes())


def audit(evaluations, bank):
    def batch_index(folder):
        result={}
        for f in folder.glob("batches-g*.jsonl"):
            for line in f.read_bytes().splitlines():
                batch=json.loads(line)
                for request in batch["requests"]:
                    key=(request["seed"],batch["batch_id"])
                    assert key not in result
                    result[key]=(f.stem.split("-")[-1],batch["batch_size"])
        return result
    base={}
    pairs=Counter()
    report={}
    for name in ("slot1-final","regrasp-early","regrasp-best","regrasp-final"):
        root=evaluations/f"cabinet-{name}-cabinet-train-origin192-v1"/"formal/A"
        batches=batch_index(root)
        records=[]
        nsuccess=0
        for seed in bank["seeds"]:
            ep=root/f"seed-{seed}"
            outcome=read(ep/"result.json")
            assert outcome["language_protocol"]==bank["sha256"]
            success=bool(outcome["native_success"])
            nsuccess+=success
            first=json.loads((ep/"chunks.jsonl").read_bytes().splitlines()[0])
            assert first["start"]==0 and first.get("route",["task"]) in (None,[],["task"])
            gpu,count=batches[seed,first["batch"]]
            with np.load(ep/"input-0000.npz") as data:
                inputs=(gpu,first["instruction"],first["noise_seed"],*(data[k].tobytes() for k in ("model_head","wrists","state")))
                actions=data["actions"]
            if name=="slot1-final":
                base[seed]=inputs,count,actions
            else:
                ref,n,prev=base[seed]
                assert ref==inputs
                pairs[("equal_batch" if n==count else "different_batch")+("_equal_action" if np.array_equal(prev,actions) else "_different_action")]+=1
            with np.load(ep/"scorer.npz") as data:
                t=data["step_xyz_tcp_grip_qpos"]
            origin,drawer=read(ep/"initial.json")["xyz"]
            # The displacement test includes the first action closing the fingers.
            closed=np.flatnonzero(t[:,13]<=.5)
            end=int(closed[0])+1 if len(closed) else len(t)
            distance=np.linalg.norm(t[:,1:3]-origin[:2],axis=1)
            records.append((seed,distance[:end],success))
            if seed==1242:
                row=dict(first_batch=count,first_action_max_delta=float(abs(base[seed][2]-actions).max()),
                         cm_at_42=round(float(distance[41])*100,3),cm_at_50=round(float(distance[49])*100,3),
                         first_close=end,peak_before_close_cm=round(float(distance[:end].max())*100,3),
                         first_6cm=next((i+1 for i,m in enumerate(distance) if m>=.06),None))
                if name!="slot1-final":
                    slots=read(ep/"slot-events.json")
                    k=slots["events"][0]["step"]
                    assert len(slots["contacts"])==len(t)
                    z=None
                    peak=0
                    run=longest=0
                    for j in range(k,len(t)):
                        if t[j,13]>.5 or slots["contacts"][j][0]!=3:
                            z=None
                            run=0
                            continue
                        if z is None:z=float(t[j,3])
                        run+=1
                        longest=max(longest,run)
                        peak=max(peak,float(t[j,3])-z)
                    row.update(events=slots["events"],longest_hold=longest,peak_lift_mm=round(1000*peak,3),
                               drawer_entry_cm=round(float(drawer[1]-t[k-1,5])*100,3))
        # Offline sensitivity only. Nothing after a hypothetical intervention is simulated.
        sensitivity={}
        for cm in (5,4,3.5,3):
            extra=[(s,ok) for s,d,ok in records if cm/100<=d.max()<.06]
            sensitivity[str(cm)]=dict(new=len(extra),previously_successful=sum(ok for _,ok in extra),
                                      seeds=[s for s,_ in extra],
                                      first_step={str(s):int(np.flatnonzero(d>=cm/100)[0])+1
                                                  for s,d,ok in records if cm/100<=d.max()<.06})
        report[name]=dict(success=nsuccess,seed1242=row,preclose_threshold_cm=sensitivity)
    assert sum(pairs.values())==576
    return dict(cohort=bank["sha256"],pairs=dict(pairs),runs=report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("evaluation_dir",type=Path)
    p.add_argument("bank",type=Path)
    args=p.parse_args()
    print(json.dumps(audit(args.evaluation_dir,read(args.bank)),indent=2))
