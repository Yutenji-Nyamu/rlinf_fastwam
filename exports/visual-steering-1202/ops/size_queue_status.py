"""Small public progress snapshot. Never copies model weights or episode archives."""
from collections import Counter
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import shutil
import subprocess

from size_runtime import B, OUT


def read(path):
    return json.loads(path.read_bytes())


def main():
    state=B/"size-ranking-1207"
    runs=[]
    for cohort in sorted((OUT/"evaluation").glob("*/*/[AB]")):
        results=[read(f) for f in cohort.glob("seed-*/result.json")]
        stats=Counter(x["native_success"] for x in results)
        batches=Counter()
        for f in cohort.glob("batches-g*.jsonl"):
            for line in f.read_bytes().splitlines(keepends=True):
                if line.endswith(b"\n"):
                    batches[json.loads(line)["batch_size"]]+=1
        runs.append(dict(run=str(cohort.relative_to(OUT)), completed=len(results),
                         native_success=stats[True],interventions=sum(x["interventions"] for x in results),
                         initialized=sum(1 for _ in cohort.glob("seed-*/initial.json")),
                         model_batches=sum(batches.values()),max_batch=max(batches,default=0)))
    cards=subprocess.check_output(["nvidia-smi","-i","5,6",
       "--query-gpu=index,memory.used,memory.total,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    samples=[[int(x) for x in line.split(",")] for line in cards.strip().splitlines()]
    report=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                queue=read(state/"queue.json"),grpo=read(state/"grpo-handoff.json")["checkpoint"],
                cards=[dict(zip(("physical","used_mib","total_mib","active_percent"),row)) for row in samples],
                available_gib={p:round(shutil.disk_usage(p).free/2**30) for p in ("/home","/data","/data2")},
                runs=runs)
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
