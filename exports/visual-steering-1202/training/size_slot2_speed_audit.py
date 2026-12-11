"""Isolated whole-update comparisons, scheduled at a completed slot-2 checkpoint."""
import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace
from omegaconf import OmegaConf, open_dict
from size_batch32_trial import launch, summarize


def main():
    parser=argparse.ArgumentParser()
    for key in ("job","checkpoint","output","policy"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--remaining",action="store_true")
    args=parser.parse_args()
    (args.output/"shared").mkdir(parents=True,exist_ok=True)
    cfg=OmegaConf.load(sorted(args.job.glob("launches/*/size_ranking.yaml"))[-1])
    retained=list(cfg.actor.size_retained_layers)
    assert len(retained)==6 and cfg.actor.micro_batch_size==16 and cfg.data.size_phase_clip
    target=args.output/"results.json"
    results=json.loads(target.read_text()) if args.remaining else {}
    def sample(name,variant,options,profile=False):
        config=OmegaConf.create(OmegaConf.to_container(cfg,resolve=True))
        with open_dict(config.actor):
            config.actor.size_slot2_trial=variant
            for k,v in options.items():config.actor[k]=v
        run=SimpleNamespace(output=args.output,checkpoint=args.checkpoint,prompt_length=None,
                            warmup=3,steps=8,profile=profile)
        path=args.output/name
        if not path.exists():
            path,failed=launch(run,config,len(retained),16,layers=retained,case_name=name)
            if failed:return failed
        if not all((path/f"rank-{i}.json").exists() for i in (0,1)):
            raise RuntimeError(f"Missing rank receipts for {name}")
        r=summarize(path,args.output/"native")
        r["exact"]=all(x==0 for x in r["checked_loss_diffs"]) and all(
            r[k]["max_abs"]==0 and r[k]["ref_nonzero"]>0 for k in ("gradient","update"))
        r["allocator"]=[json.loads((path/f"allocator-{i}.json").read_text()) for i in (0,1)]
        return r
    candidates=[("native","native",{}),("gate","gate",{"size_sort_gate":"pair"}),
                ("angles","angles",{"size_share_joint_angles":True,"size_final_action_queries":0}),
                ("two-projections","two-projections",{"size_saved_mlp_layers":[4,10]}),
                ("skip-block","skip-block",{}),("fuse-score","fuse-score",{}),
                ("native-repeat","native",{})]
    pending=[("native-repeat","native",{}),("second-window","followup",{})] if args.remaining else candidates
    for name,variant,options in pending:
        try:
            results[name]=sample(name,variant,options,profile=(name=="native"))
        except Exception as err:
            results[name]={"status":"error","message":str(err)}
        target.write_text(json.dumps(results,indent=2))
        print(name,results[name].get("median_update_s"),results[name].get("status"),flush=True)
    controls=[results[n] for n in ("native","native-repeat")]
    if any(r.get("status")!="ok" for r in controls):return
    extra=args.output/"confirmed-extra.json"
    if extra.is_file():
        name=json.loads(extra.read_text())["name"]
        if name in ("fuse-score","skip-products"):
            policy=json.loads(args.policy.read_text())
            policy.update(slot2_attention_mode=name,attention_evidence=str(args.output/("confirm-"+name)))
            tmp=args.policy.with_suffix(".audit-next")
            tmp.write_text(json.dumps(policy,indent=2))
            tmp.replace(args.policy)
            return
    # Confirm a portable option with a second isolated run before promotion.
    def beat(candidate,base):
        if not candidate.get("exact"):return False
        a=candidate["elapsed_updates_s"];b=base["elapsed_updates_s"]
        return all(statistics.median(a[i:i+4])<statistics.median(b[i:i+4]) for i in (0,4))
    leaders=[(n,v,o) for n,v,o in candidates[1:3] if all(beat(results[n],r) for r in controls)]
    if not leaders:return
    name,variant,opts=min(leaders,key=lambda row:results[row[0]]["median_update_s"])
    confirm=sample("confirm-"+name,variant,opts)
    results["confirm-"+name]=confirm
    target.write_text(json.dumps(results,indent=2))
    if all(beat(confirm,r) for r in controls):
        policy=json.loads(args.policy.read_text())
        assert policy["micro"]==16 and policy["layers"]==retained
        policy["slot2_verified_flags"]=opts
        policy["slot2_trial_report"]=str(target)
        tmp=args.policy.with_suffix(".audit-next")
        tmp.write_text(json.dumps(policy,indent=2))
        tmp.replace(args.policy)


if __name__=="__main__":
    main()
