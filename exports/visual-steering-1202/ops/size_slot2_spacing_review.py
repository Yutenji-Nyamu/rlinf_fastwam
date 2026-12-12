"""Replay adjacent-pair checks without changing any action, score or prompt route."""
import json
from pathlib import Path
import numpy as np

OBJECTS = ("large","middle","small")
WINDOWS = (1,5,20,50,100,150,200)


def gaps(folder):
    record=json.loads((folder/"result.json").read_bytes())
    events=json.loads((folder/"slot-events.json").read_bytes())["events"]
    with np.load(folder/"scorer.npz") as data:
        trajectory=data["step_xyz_tcp_grip_qpos"]
    assert int(trajectory[-1,0])==record["steps"]
    xyz=trajectory[:,1:10].reshape(-1,3,3)
    dx=np.diff(xyz[:,:,0],axis=1)
    dy=np.abs(np.diff(xyz[:,:,1],axis=1))
    placed=np.zeros((len(xyz),3),dtype=bool)
    for event in events:
        if event["kind"] in ("placed","restored","revoked"):
            i=event["step"]-1
            assert trajectory[i,0]==event["step"]
            placed[i:,OBJECTS.index(event["object"])]=event["kind"]!="revoked"
    eligible=placed[:,:-1] & placed[:,1:]
    invalid=eligible & ~((dx>0)&(dx<.13)&(dy<.03))
    def first(col,n):
        edges=np.diff(np.r_[False,col,False].astype(int))
        starts=np.flatnonzero(edges==1)
        lengths=np.flatnonzero(edges==-1)-starts
        return next((int(b+n) for b,k in zip(starts,lengths) if k>=n),None)
    # Candidate: the same finished pair violates spacing throughout one policy chunk
    # while both open grippers stay still. No action or placement state is edited.
    idle=settled=None
    for pair in invalid.T:
        active=placed.all(1) & pair & (trajectory[:,16:18]>.8).all(1)
        edges=np.diff(np.r_[False,active,False].astype(int))
        for begin,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            for i in range(begin+50,end+1):
                if np.ptp(trajectory[i-50:i,1:10],axis=0).max() < .005:
                    settled=i if settled is None else min(settled,i)
                if np.ptp(trajectory[i-50:i,10:16],axis=0).max() < .005:
                    idle=i if idle is None else min(idle,i)
    return dict(still_step=idle,settled=settled,won=record["native_success"],done=bool(placed[-1].all()),
                first={n:[first(x,n) for x in invalid.T] for n in WINDOWS},
                all_done={n:first(placed.all(1)&invalid.any(1),n) for n in WINDOWS},
                dx=(dx[-1]*1000).round(3).tolist(),dy=(dy[-1]*1000).round(3).tolist())


def compare(policies):
    def load(path):
        scores={int(f.parent.name[5:]):json.loads(f.read_bytes()) for f in path.glob('seed-*/result.json')}
        assert len(scores)==192
        return scores
    results={k:load(p) for k,p in policies.items()}
    goals={s:r["goal"] for s,r in next(iter(results.values())).items()}
    assert all({s:r["goal"] for s,r in group.items()}==goals for group in results.values())
    wins={k:{s for s,r in group.items() if r["native_success"]} for k,group in results.items()}
    report=dict(n=192,scores={k:len(w) for k,w in wins.items()},
                only={k:{z:len(w-y) for z,y in wins.items()} for k,w in wins.items()},spacings={})
    for k,path in policies.items():
        if k not in ("final","best","early"):continue
        rows={s:gaps(path/f"seed-{s}") for s in goals}
        stats={}
        for window in WINDOWS:
            flagged={s for s,r in rows.items() if any(r["first"][window])}
            over={s for s,r in rows.items() if r["all_done"][window]}
            stats[window]=dict(success=sorted(flagged&wins[k]),failure=sorted(flagged-wins[k]),done_success=sorted(over&wins[k]),done_failure=sorted(over-wins[k]))
        quiet={s:r["still_step"] for s,r in rows.items() if r["still_step"] is not None}
        settled={s:r["settled"] for s,r in rows.items() if r["settled"] is not None}
        report["spacings"][k]=dict(flags=stats,settled=settled,settled_success=sorted(set(settled)&wins[k]),still_success=sorted(set(quiet)&wins[k]),still_step=quiet,failed_after_done={s:r for s,r in rows.items() if r["done"] and not r["won"]})
    return report


if __name__ == "__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    labels={"base":"base","ae":"action-expert-raw-step-46000","one":"prompt-task-256-cspd-adamw-step-50000",
            **{r:"slot2-privileged-"+r for r in ("final","best","early")}}
    dirs={k:args.root/(v+"-train-origin192-v1")/"formal/A" for k,v in labels.items()}
    result=compare(dirs)
    args.output.write_text(json.dumps(result,indent=1)+"\n")
