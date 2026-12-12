"""Explain first missing lifts in the paired final sorting runs from step-aligned simulator contacts."""
from pathlib import Path
import json,sys
import numpy as np
from collections import Counter


def first(m):
    return int(np.argmax(m)+1) if np.any(m) else None


def measure(data,root,baseline):
    cases=[]
    for seed in sorted(map(int,data["seeds"])):
        v=data[str(seed)]
        xyz=v[:,1:10].reshape(-1,3,3)
        seq=np.concatenate([np.full(j-i,k)for i,j,k in data[str(seed)+"r"]])
        h=(xyz[:,:,2]-xyz[0,:,2])*1000
        missed=[b for b in (2,1,0) if h[:,b].max()<=25]
        k=missed[0]
        q=np.load(root/f"sort-{seed}.npz")
        assert not np.any(q["error"]) and len(q["error"])==len(seq)==len(v)
        m=q["mask"][:,k,:];bi=(m==3).any(axis=1);touch=(m!=0).any(axis=1)
        seg=np.where(np.diff(np.r_[False,bi,False].astype(int))!=0)[0].reshape(-1,2)
        t=int(np.where(seq==k)[0][0])
        movement=np.linalg.norm(xyz[:,k,:2]-xyz[0,k,:2],axis=1)*1e3
        rot=q["quat"][:,k]
        tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(rot[:,1:3]**2,axis=1),-1,1)))
        assert tilt[0]<5
        paired=baseline(seed,k)
        cases.append(dict(seed=seed,block="LMS"[k],missing="".join("LMS"[b] for b in missed),
                          actions=len(v),route_start=t,reference_lift=paired,
                          any_finger=first(touch),two_fingers=first(bi),pinch_steps=int(bi.sum()),
                          max_pinch=max([int(j-i)for i,j in seg]+[0]),
                          pinch_intervals=[[int(i+1),int(j)]for i,j in seg],
                          peak_center_mm=round(float(h[:,k].max()),2),
                          peak_tilt_deg=round(float(tilt.max()),1),
                          horizontal_mm=round(float(movement.max()),2),
                          first_over_10mm=first(movement>10),tilted=first(tilt>=90),
                          step_at_peak=int(np.argmax(h[:,k])+1),
                          tilt_at_peak=round(float(tilt[np.argmax(h[:,k])]),1)))
    return dict(episodes=len(cases),steps=sum(r['actions']for r in cases),
                first_missing=Counter(r["block"]for r in cases),tilt90=sum(bool(r["tilted"])for r in cases),
                tipped_by_route=sum(r["tilted"] is not None and r["tilted"]<=r["route_start"]for r in cases),
                tipped_by_block=Counter(r["block"]for r in cases if r["tilted"]),
                touched_both=sum(bool(r["two_fingers"])for r in cases),paired_lift=sum(bool(r["reference_lift"])for r in cases),rows=cases)


def load_records(ref,routed,ids):
    data={"seeds":ids}
    def reference(seed,k):
        with np.load(ref/f"seed-{seed}/scorer.npz") as f:
            z=f["step_xyz_tcp_grip_qpos"][:,3+3*k]
        return first(z-z[0]>.025)
    for seed in ids:
        f=routed/f'seed-{seed}'
        with np.load(f/'scorer.npz') as raw:data[str(seed)]=raw["step_xyz_tcp_grip_qpos"][:,:18]
        logs=[json.loads(x)for x in (f/"chunks.jsonl").read_text().splitlines()]
        data[str(seed)+'r']=np.array([[r["start"],r["end"],['subtask_large','subtask_middle','subtask_small','task'].index(r["route"][0])]for r in logs])
    return data,reference

if __name__=="__main__":
    from physical_replay import SORT,WORK,B
    ref=SORT.parents[2]/"prompt-task-256-cspd-adamw-step-50000-train-origin192-v1/formal/A"
    rows=json.loads((B/'public/sorting-contact-1212.json').read_bytes())
    data,other=load_records(ref,SORT,[r["seed"]for r in rows if not r["win"] and r["other"] and r["raised"]!=3])
    result=measure(data,WORK,other)
    print({k:v for k,v in result.items() if k!="rows"})
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+"\n")
