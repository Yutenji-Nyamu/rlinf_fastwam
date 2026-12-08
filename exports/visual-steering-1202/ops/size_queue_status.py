"""Small public progress snapshot. Never copies model weights or episode archives."""
from collections import Counter
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import shutil
import subprocess

from size_runtime import B, OUT, EVALUATION, SFT_STEPS, FULL_SAVE_INTERVAL, PROMPT_SAVE_INTERVAL


def read(path):
    return json.loads(path.read_bytes())


def main():
    state=B/"size-ranking-1207"
    runs=[]
    for cohort in sorted(EVALUATION.glob("*/*/[AB]")):
        results=[read(f) for f in cohort.glob("seed-*/result.json")]
        all_results=len(results)
        label,split=cohort.parents[1].name,cohort.parent.name
        bank=("formal" if label=="base" else "formal-guidance" if label=="guided" or label.startswith("prompt-guide-")
              else "formal-sorting") if split=="formal" else split
        file=EVALUATION/f"seeds-{bank}.json"
        chosen=set(read(file)["seeds"]) if file.exists() else None
        in_bank=lambda seed: chosen is None or seed in chosen
        results=[r for r in results if in_bank(r["seed"])]
        stats=Counter(x["native_success"] for x in results)
        batches=Counter()
        for f in cohort.glob("batches-g*.jsonl"):
            for line in f.read_bytes().splitlines(keepends=True):
                if line.endswith(b"\n"):
                    batches[json.loads(line)["batch_size"]]+=1
        runs.append(dict(run=str(cohort.relative_to(OUT)), completed=len(results),
                         native_success=stats[True],interventions=sum(x["interventions"] for x in results),
                         target=len(chosen) if chosen is not None else None,
                         archived_extra_completed=all_results-len(results),
                         agent_errors=sum(x.get("agent_unavailable",0) for x in results),
                         initialized=sum(in_bank(int(f.parent.name[5:])) for f in cohort.glob("seed-*/initial.json")),
                         model_batches=sum(batches.values()),max_batch=max(batches,default=0)))
    cards=subprocess.check_output(["nvidia-smi","-i","5,6",
       "--query-gpu=index,memory.used,memory.total,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    samples=[[int(x) for x in line.split(",")] for line in cards.strip().splitlines()]
    report=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                queue=read(state/"queue.json"),grpo=read(state/"grpo-handoff.json")["checkpoint"],
                cards=[dict(zip(("physical","used_mib","total_mib","active_percent"),row)) for row in samples],
                available_gib={p:round(shutil.disk_usage(p).free/2**30) for p in ("/home","/data","/data2")},
                runs=runs)
    active=report["queue"]
    if active.get("stage") in ("evaluation","loading_policy"):
        label="/".join(("evaluation96",active["label"],active["split"],active["condition"]))
        row=next((r for r in runs if r["run"]==label),None)
        if row:
            active["complete"]=row["completed"]
            active["success"]=row["native_success"]
    if (state/"owner-upgrade.json").is_file():
        report["queue_upgrade"]=read(state/"owner-upgrade.json")
    memory={row.split(":")[0]:int(row.split()[1])/2**20 for row in Path("/proc/meminfo").read_text().splitlines()
            if row.startswith(("MemTotal:","MemAvailable:","SwapTotal:","SwapFree:"))}
    report["host"]=dict(cpu_threads=os.cpu_count(),load_average=os.getloadavg(),memory_gib=memory,
                        disk_percent={p:round(100*(u.total-u.free)/u.total,1)
                                      for p in ("/home","/data","/data2") for u in [shutil.disk_usage(p)]})
    jobs=['action-expert-raw',*(f'prompt-task-{n}' for n in (8,16,32)),
          'action-expert-guide',*(f'prompt-guide-{n}' for n in (8,16,32))]
    report["training"]=[]
    for job in jobs:
        job_dir=OUT/"training"/job
        saved=[int(m.parent.name.removeprefix("global_step_")) for m in (job_dir/"checkpoints").glob("global_step_*/size_complete.json")]
        report["training"].append(dict(job=job,target=SFT_STEPS,last_complete=max(saved,default=0),
                                  save_every=PROMPT_SAVE_INTERVAL if job.startswith("prompt-") else FULL_SAVE_INTERVAL))
    raw=OUT/"training/action-expert-raw"
    sample=raw/"checkpoints/global_step_5000/actor"
    weights=Path("actor/model_state_dict/full_weights.pt")
    if (sample.parent/weights).is_file():
        mids=[]
        for marker in sorted((raw/"evaluation-weights").glob("global_step_*/inference-only.json")):
            archive=read(marker)
            full=raw/"checkpoints"/marker.parent.name/weights
            mids.append(dict(step=archive["step"],bytes=archive["bytes"],
                             shared_with_full=(marker.parent/weights).samefile(full) if full.exists() else None))
        report["action_expert_archives"]=dict(sample_full_bytes=sum(p.stat().st_size for p in sample.parent.rglob("*") if p.is_file()),
                sample_inference_bytes=(sample.parent/weights).stat().st_size,full_every=1000,
                evaluation_every=500,intermediate_weights=mids)
    for c in ("A","B"):
        path=OUT/f"capacity-{c}.json"
        if path.exists():
            report[f"capacity_{c}"]=read(path)
    dst=OUT/"status-public.json"
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(dst)
    print(json.dumps(report))


if __name__=="__main__":
    main()
