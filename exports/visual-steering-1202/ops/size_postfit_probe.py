"""One-shot timing experiment after the sorting prompt reaches its final checkpoint."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def run_requested(job, request):
    if job.name != "prompt-task-32":
        return
    queue = Path(__file__).resolve().parents[1]/"size-ranking-1207"/"queue.json"
    owner = json.loads(queue.read_bytes())
    if owner.get("pid") != os.getppid() or owner.get("job") != job.name:
        return
    base = Path(__file__).resolve().parents[1]
    staged = base/"size-ranking-1207"/"input-research-261209"/"training"
    training = staged if (staged/"size_input_trial.py").is_file() else base/"training"
    output=job/"input-trials"/str(time.time_ns())
    output.mkdir(parents=True)
    request.rename(output/"request.json")
    config=max(job.glob("launches/*/size_ranking.yaml"),key=lambda p:p.stat().st_mtime_ns)
    (output/"sorting.yaml").write_bytes(config.read_bytes())
    env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(training),os.environ.get("PYTHONPATH","")]))
    checkpoint=job/"checkpoints/global_step_40000"
    with (output/"trial.log").open("w") as log:
        proc=subprocess.run([sys.executable,"-uB",str(training/"size_input_trial.py"),str(job),str(checkpoint),str(output)],
                            cwd=training.parent,env=env,stdout=log,stderr=subprocess.STDOUT)
    proof=output/"comparison.json"
    choice=dict(proof=str(proof),active=json.loads(proof.read_bytes())["active"]) if proc.returncode==0 and proof.is_file() else dict(
        proof=str(output),active=[],error=f"trial exit {proc.returncode}")
    temp=job/"input-choice.partial"
    temp.write_text(json.dumps(choice,indent=2))
    temp.replace(job/"input-choice.json")
