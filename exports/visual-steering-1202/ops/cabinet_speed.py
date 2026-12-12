"""Forward selection on drawer data. Pick using the slower rank and exact two-update checks."""
import copy
import time
from statistics import median
from types import SimpleNamespace

from omegaconf import open_dict
from cabinet_experiment import read, save


def qualify(slot, phase, job, cfg, root, status):
    from size_batch32_trial import launch, summarize
    from size_prompt_step_trial import CASES
    report=root/f"slot{slot}-qualification.json"
    if report.exists():return
    out=root/f"slot{slot}-trial"/str(time.time_ns())
    (out/"shared").mkdir(parents=True)
    args=SimpleNamespace(output=out,checkpoint=None,prompt_length=None,warmup=2,steps=6,profile=False)
    status("cabinet_validation",slot=slot,phase=phase,directory=str(out))
    modes=["fuse-score","cast","norm","ordered","fork","dual"]
    suffix={1:"+slot1",2:"",3:"+slot3"}[slot]
    def mode(i):return "+".join(modes[:i])+suffix
    configs={"original":dict(size_slot2_attention_mode=None)}
    if slot==1:
        configs["last"]={**configs["original"],"size_action_loss_only":True}
        configs["keep8"]={**configs["last"],"size_saved_mlp_layers":list(CASES["skip8"][0])}
        configs["gate"]={**configs["keep8"],"size_sort_gate":"pair"}
    rows={}
    ref=None
    def test(name, opts,case=None):
        nonlocal ref
        c=copy.deepcopy(cfg)
        with open_dict(c.actor):
            for k,v in opts.items():c.actor[k]=v
        layers=list(c.actor.size_retained_layers)
        fail=None
        if case is None:case,fail=launch(args,c,len(layers),16,layers=layers,case_name=name)
        if fail:
            save(case/"memory.json",fail)
            result=dict(status="oom",exact=False)
        else:
            if ref is None:ref=case
            result=summarize(case,ref)
            matches=[read(case/f"rank-{i}.json")["checked_losses"]==read(ref/f"rank-{i}.json")["checked_losses"] for i in (0,1)]
            result["exact"]=all(matches) and result["checked_loss_diffs"]==[0.,0.] and all(
                result[k]["max_abs"]==0 and result[k]["elements"]==2*256*3072 for k in ("gradient","update"))
        result["settings"]=opts
        rows[name]=result
        save(out/"progress.json",rows)
        print("drawer",name,result["exact"],result.get("median_update_s"),flush=True)
    def best():
        return sorted([n for n in rows if rows[n]["exact"]],key=lambda n:rows[n]["median_update_s"])
    base=configs.get("gate",configs["original"])
    for i,name in enumerate(modes,1):
        configs[name]={**base,"size_slot2_attention_mode":mode(i)}
    def group(names,tag):
        table=out/"shared"/"drawer.json"
        save(table,names)
        layers=list(cfg.actor.size_retained_layers)
        try:
            folder,fail=launch(args,cfg,len(layers),16,layers=layers,case_name=tag)
        finally:
            table.rename(out/f"{tag}.json")
        for n,opts in names.items():
            case=folder/n
            if all((case/f"rank-{r}.json").exists()for r in range(2)):
                test(n,opts,case)
            elif fail:
                test(n,opts)
            else:raise RuntimeError(f"Incomplete drawer trial: {case}")
            if not ref:raise RuntimeError(f"Control failed: {out}")
    group(configs,"series")
    finalists=best()[:2]
    scores={}
    group({name+"-repeat":configs[name] for name in reversed(finalists)},"repeat")
    for name in finalists:
        repeat=name+"-repeat"
        if rows[repeat]["exact"]:
            scores[name]=median(rows[name]["elapsed_updates_s"]+rows[repeat]["elapsed_updates_s"])
    if not scores:raise RuntimeError(f"No reproducible match: {out}")
    winner=min(scores,key=scores.get)
    save(report,dict(folder=str(out),cases=rows,seconds=scores,winner=winner,installed=configs[winner],
                     phase=phase,slot=slot,exact=True))
