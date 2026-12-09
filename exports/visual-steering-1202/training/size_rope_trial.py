"""Compare whole sorting optimizer steps with native and shared rotary tables."""
import argparse
import json
from pathlib import Path
import statistics

from omegaconf import OmegaConf
from size_batch32_trial import launch
from size_vision_trial import summarize, verify


def run(job, checkpoint, output, baseline_config):
    from types import SimpleNamespace
    cfg=OmegaConf.create(OmegaConf.to_container(baseline_config,resolve=True))
    if not cfg.actor.get("size_shared_vision_key"):
        raise ValueError("Compare both modes with the production shared vision bank")
    args=SimpleNamespace(checkpoint=checkpoint,output=output,warmup=4,steps=20,profile=False,prompt_length=None)
    (output/"shared").mkdir(parents=True)
    cfg.actor.size_vision_trial_keys=True
    layers=list(cfg.actor.size_retained_layers)
    reports={}
    for name, enabled in (("native",False),("shared-angles",True)):
        cfg.actor.size_share_joint_angles=enabled
        folder,fail=launch(args,cfg,len(layers),16,layers=layers,case_name=name,probe_kind="vision")
        if fail:
            raise RuntimeError(str(fail))
        reports[name]=[json.loads((folder/f"rank-{r}.json").read_bytes()) for r in (0,1)]
    diffs=verify({"baseline":reports["native"],"cached":reports["shared-angles"]},4+args.warmup+args.steps,cfg.actor.get("prompt_length",0))
    timings={k:summarize(v) for k,v in reports.items()}
    # Use both halves to guard against a transient GPU clock or initialization effect.
    halves=[statistics.median(timings["native"]["seconds"][i:i+10])-statistics.median(timings["shared-angles"]["seconds"][i:i+10]) for i in (0,10)]
    result=dict(job=job.name,checkpoint=checkpoint.name,retained=layers,steps=args.steps,exact=not diffs,differences=diffs,
                trainable=sum(r["initial"]["elements"] for r in reports["native"]),timings=timings,
                half_savings_s=halves,apply=not diffs and min(halves)>0 and
                timings["shared-angles"]["windows_per_s"]>timings["native"]["windows_per_s"]*1.01)
    result["phase_ms"] = {k:{part:statistics.median(max(pair) for pair in zip(*[
        [sample[part] for sample in rank["phase_ms"]] for rank in ranks]))
        for part in ("forward","backward","optimizer")} for k,ranks in reports.items()}
    result["device_ops_native"] = [r.get("device_ops",[]) for r in reports["native"]]
    (output/"comparison.json").write_text(json.dumps(result,indent=2))
    return result


def configure(config,job):
    import os
    import subprocess
    import time
    import sys
    req=job/"rope-trial-request.json"
    result_path=job/"rope-choice.json"
    if req.is_file():
        dest=job/"rope-trials"/str(time.time_ns())
        dest.mkdir(parents=True)
        req.rename(dest/"request.json")
        cfg=dest/"sorting.yaml"
        OmegaConf.save(config,cfg)
        try:
            checkpoint=max((p.parent for p in (job/"checkpoints").glob("global_step_*/size_complete.json")),key=lambda p:int(p.name[12:]))
            with (dest/"trial.log").open("w") as out:
                subprocess.run([sys.executable,"-uB",__file__,"--job",str(job),"--checkpoint",str(checkpoint),
                                "--config",str(cfg),"--output",str(dest)],check=True,stdout=out,stderr=subprocess.STDOUT)
            result=json.loads((dest/"comparison.json").read_bytes())
            applied=dict(proof=str(dest/"comparison.json"),enabled=result["apply"])
        except (OSError,ValueError,subprocess.CalledProcessError) as error:
            applied=dict(proof=str(dest),enabled=False,error=str(error))
        temp=result_path.with_suffix(".partial")
        temp.write_text(json.dumps(applied,indent=2))
        os.replace(temp,result_path)
    if result_path.is_file():
        config.actor.size_share_joint_angles=bool(json.loads(result_path.read_bytes())["enabled"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("job","checkpoint","config","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    run(a.job,a.checkpoint,a.output,OmegaConf.load(a.config))
