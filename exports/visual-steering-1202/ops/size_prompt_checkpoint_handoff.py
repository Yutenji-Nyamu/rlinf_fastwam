"""Hand off only the active AdamW 256-row driver when its next checkpoint is complete."""
import json
import os
from pathlib import Path
import signal
import time

from size_queue_handoff import process, REQUEST, STATE
from size_runtime import OUT

def read(path):
    return json.loads(path.read_bytes())

def main():
    job = OUT/"training/prompt-task-256-cspd-adamw"
    q = read(STATE/"queue.json")
    receipt = read(REQUEST)
    owner = process(q["pid"],"size_experiment_queue.py")
    assert q["directory"]==str(job) and q["stage"]=="training" and q["target"]==50000 and receipt["previous"]==owner
    assert process(receipt["successor"]["pid"],"size_queue_handoff.py")==receipt["successor"]
    run=max(job.glob("launches/*/driver-identity.json"),key=lambda p:p.stat().st_mtime)
    ident=read(run)
    driver=process(ident["pid"],"acceptance_driver.py")
    def parent(pid):
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[1])
    wrapper=process(parent(driver["pid"]),"size_train.py")
    assert parent(wrapper["pid"])==owner["pid"] and int(driver["start"])==ident["start"]
    assert ident["physical_gpus"]==[5,6] and ident["namespace"]=="VisualSteeringSftSize"
    def last():
        return max(int(p.parent.name[12:]) for p in (job/"checkpoints").glob("global_step_*/size_complete.json"))
    first=last()
    fd=os.pidfd_open(driver["pid"])
    try:
        assert process(driver["pid"],"acceptance_driver.py")==driver
        while (step:=last())<=first:
            if (run.parent/"outcome.json").exists():raise RuntimeError("Driver finished before the boundary")
            time.sleep(.5)
        if step>=q["target"]:return
        saved=job/"checkpoints"/f"global_step_{step}"
        assert all((saved/name).is_file() for name in ("size_prompt.pt","prompt-rank-0.pt","prompt-rank-1.pt"))
        assert process(receipt["successor"]["pid"],"size_queue_handoff.py")==receipt["successor"]
        spec={"step":step,"time":time.time(),"driver":driver,"cards":[5,6]}
        req=job/"step-trial-request.json"
        temp=req.with_suffix(".tmp")
        temp.write_text(json.dumps(spec));temp.replace(req)
        signal.pidfd_send_signal(fd,signal.SIGTERM)
        (STATE/"prompt-boundary-receipt.json").write_text(json.dumps(spec))
    finally:
        os.close(fd)

if __name__=="__main__":
    main()
