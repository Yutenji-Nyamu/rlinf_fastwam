"""Matched first-window response, and which controls were actually reached by the task clock."""
from pathlib import Path
import json
import sys
import numpy as np
from collections import defaultdict,Counter


def read(p):
    return json.loads(p.read_bytes())


def quantile(a):
    return [round(float(z),4) for z in np.percentile(a,[25,50,75,95,100])]


def analyze(root):
    s=root/"guided-selection"
    specs=read(s/"candidates.json")
    group={i:defaultdict(list) for i in (50000,44000,45000)}
    events=defaultdict(list)
    n=Counter()
    examples={}
    paired=Counter()
    for spec in specs:
        k,step=spec["budget"],spec["step"]
        if k!=0 and (step!=44000 or k!=4) and k!=1:
            continue
        root=s/"rollouts"/spec["label"]/"formal/A"
        if k==0:
            refs={}
        for case in sorted(root.glob("seed-*")):
            if not (case/"result.json").exists():
                continue
            seed=int(case.name[5:])
            ok=read(case/"result.json")["native_success"]
            cs=[json.loads(l) for l in (case/'chunks.jsonl').read_bytes().splitlines()]
            def action(start):
                with np.load(case/f"input-{start:04d}.npz",allow_pickle=False) as d:
                    return d["actions"].astype(float)
            a=action(0)
            if not k:
                refs[seed]=(a,ok)
            if k==1:
                b,old=refs[seed]
                goals=cs[0]["gar"]["goals"]
                assert len(goals)==1 and goals[0]['role']=='pick' and goals[0]['slot']==49
                target=goals[0]['values'][5]
                change=np.rad2deg(target-b[48,5])
                if abs(change)>=30:
                    diff=np.rad2deg(a[:,5]-b[:,5])
                    assert abs(diff[48]-change)<1e-4
                    group[step]["big"].append([abs(change),abs(diff[47]),abs(diff[49]),diff[47]/change,diff[49]/change])
                    paired["win_then_loss"]+=int(old and not ok)
                    paired["loss_then_win"]+=int(ok and not old)
                    paired["within10pct"]+=int(max(abs(diff[47]),abs(diff[49]))<abs(change)*.1)
            if step==44000 and k==4:
                for c in cs:
                    if not c["gar"]["goals"]:
                        continue
                    actions=action(c["start"])
                    for goal in c["gar"]["goals"]:
                        name,idx,slot=goal["role"],goal["offset"],goal["slot"]
                        n[name+"-all"]+=1
                        if c['start']+slot>c['end']:
                            n[name+"-past"]+=1
                            continue
                        if idx not in (0,7) or slot==1 or slot==50:
                            continue
                        l=actions[slot-2:slot+1,idx:idx+6]
                        delta=np.abs(np.rad2deg(l[1]-l[0]))
                        j=int(delta.argmax())
                        events[name].append((float(delta[j]),int(j+1),float(np.rad2deg(abs(l[1,j]-l[2,j])))))
            if step==44000 and seed in (1258,61,1519,514,553,1873,1176,563,1008,1692):
                init=np.asarray(read(case/"initial.json")['xyz'])
                with np.load(case/"scorer.npz",allow_pickle=False) as data:
                    m=data["step_xyz_tcp_grip_qpos"]
                movement=np.linalg.norm(m[:,1:3]-init[0,:2],axis=1)*1000
                phase=np.array([31,42,45,46,47,48,49,50,51,55,60,64,70,100,145,195,200,210,220,227,235,236,237,240,245,250,260,270,len(m)])
                pick=sorted(set(t for t in phase.tolist() if t<=len(m)))
                samples=[]
                for t in pick:
                    row=m[t-1]
                    samples.append([t]+np.round(np.r_[movement[t-1],(row[3]-init[0,2])*1000,(init[1,1]-row[5])*1000,
                                      (row[1:3]-row[4:6])*1000,row[13:15]],2).tolist())
                examples[f'{seed}-{k}']=samples
    return dict(q=[25,50,75,95,100],columns=["target_vs_0_deg","delta48","delta50","signed_ratio48","signed_ratio50"],
                changes={k:dict(count=len(v["big"]),quantiles=[quantile(col) for col in zip(*v["big"])]) for k,v in group.items()},
                paired=dict(paired),roles={name:dict(n=len(values),jump_deg=quantile([a for a,b,c in values]),
                        over30=sum(a>=30 for a,b,c in values),joint6_over30=sum(a>=30 and b==6 for a,b,c in values))
                        for name,values in events.items()},counts=dict(n),
                snapshot_columns=["step","xy_moved_mm","z_change_mm","drawer_mm","rel_x_mm","rel_y_mm","L","R"],examples=examples)


if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1]))))
