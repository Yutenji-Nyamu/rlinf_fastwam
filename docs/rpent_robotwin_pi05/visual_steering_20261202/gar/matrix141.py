"""Run the existing three checkpoints x five budgets. Keep the v119 results contract."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

def load(path):
    return json.loads(path.read_bytes())

def select(output, checkpoints, verify_only=False):
    import gar_matrix119 as a
    import group141 as group
    q=a.q
    output=output.resolve()
    specs=a.grid(checkpoints,output)
    _,bank=q.cohort("formal",specs[0]["label"])
    assert len(bank["seeds"])==192 and bank["task"]==a.TASK and q.CARDS==(5,6)
    if verify_only:
        assert load(output/"candidates.json")==specs
    else:
        output.mkdir(parents=True,exist_ok=True)
        if (output/"selected.json").exists() or (output/"candidates.json").exists():
            raise FileExistsError('Keep completed or partial experiments separate')
        q.save(output/"candidates.json",specs)
    reports=[]
    for i,model in enumerate(checkpoints):
        entries=specs[5*i:5*i+5]
        assert all(r["checkpoint"]==str(model) and r["budget"]==k for k,r in enumerate(entries))
        if verify_only:
            with tempfile.TemporaryDirectory() as path:
                p=Path(path)/"trial"
                cfg=group.plan(p,model,bank["seeds"],range(5),1,None,entries)
                assert len(cfg["lanes"])==8 and all(len(lane)==24 for lane in cfg["lanes"])
                assert [Path(e["out"]).parents[1].name for e in cfg["entries"]]==[r["label"] for r in entries]
        else:
            path=output/("runtime-"+str(entries[0]["step"]))
            cfg=group.plan(path,model,bank["seeds"],range(5),1,None,entries)
            group.execute(path,cfg,str(q.OPS))
        for spec in entries:
            result=output/(spec["label"]+".json")
            folder=output/"rollouts"/spec["label"]/"formal/A"
            if verify_only:
                report=load(result)
                assert all(report[k]==v for k,v in spec.items())
                checks=a.audit(folder,bank,report)
                info=a.audit_guidance(folder,bank,spec["budget"],checks["calls"])
                assert all(report[k]==v for k,v in {**checks,**info}.items())
            else:
                report={**spec,**load(folder/"verified.json")}
                q.save(result, report)
            reports.append(report)
            print(spec["step"],spec["budget"],report["success"],report["calls"],flush=True)
    m=a.summarize(reports)
    best=max(reports[::5],key=lambda r:r["success"])
    if verify_only:
        assert m==load(output/"matrix.json") and best==load(output/"selected.json")
    else:
        q.save(output/"matrix.json",m)
        q.save(output/"selected.json",best)
    print("matrix verified",m["total_episodes"],sum(x["calls"] for x in reports),
          best["step"],best["success"],flush=True)
    return best

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["select","check"])
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--ops",type=Path)
    parser.add_argument("checkpoints",nargs=3,type=Path)
    opts=parser.parse_args()
    if opts.ops is not None:
        sys.path.insert(0,str(opts.ops.resolve(strict=True)))
    select(opts.output,opts.checkpoints,opts.command=="check")
