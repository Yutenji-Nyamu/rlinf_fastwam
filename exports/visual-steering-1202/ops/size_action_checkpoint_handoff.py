"""Apply the authorized size SFT update at the next completed, owned action-expert checkpoint."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from size_queue_handoff import process, REQUEST, STATE
from size_runtime import OUT, B, SORTING_STEPS

def read(path):
    return json.loads(path.read_bytes())

def main():
    if not hasattr(os,"pidfd_open") or not hasattr(signal,"pidfd_send_signal"):
        system_python="/usr/bin/python3"
        if Path(sys.executable).resolve()!=Path(system_python).resolve():
            os.execv(system_python,[system_python,"-uB",str(Path(__file__).resolve())])
        raise RuntimeError("The handoff requires Linux pidfds")
    state=read(STATE/"queue.json")
    root=OUT/"training/action-expert-raw"
    if state.get("directory")!=str(root) or state["target"]!=SORTING_STEPS or state["stage"]!="training":
        raise RuntimeError("Action-expert continuation is not active")
    owner=process(state["pid"],"size_experiment_queue.py")
    module=B/"ops/size_queue_handoff.py"
    run=max(root.glob("launches/*/driver-identity.json"))
    ident=read(run)
    driver=process(ident["pid"],"acceptance_driver.py")
    if ident["physical_gpus"]!=[5,6] or ident["namespace"]!="VisualSteeringSftSize" or int(driver["start"])!=ident["start"]:
        raise ValueError("Unexpected driver scope")
    def parent(pid):
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[1])
    wrapper=parent(driver["pid"])
    if parent(wrapper)!=owner["pid"] or process(wrapper,"size_train.py")["pid"]!=wrapper:
        raise ValueError("Driver is not a child of the sorting queue")
    def latest():
        return max((read(f)["step"] for f in (root/"checkpoints").glob("global_step_*/size_complete.json")),default=0)
    first=latest()
    if REQUEST.is_file() and read(REQUEST)["previous"]==owner and process(read(REQUEST)["successor"]["pid"],module.name)==read(REQUEST)["successor"]:
        successor=read(REQUEST)["successor"]["pid"]
    else:
        successor=0
    if not successor:
        with (STATE/"action-activation-owner.log").open("ab") as log:
            replacement=subprocess.Popen([sys.executable,"-uB",str(module),str(owner["pid"])],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        successor=replacement.pid
        while not (REQUEST.is_file() and read(REQUEST)["successor"]["pid"]==successor):
            if replacement.poll() is not None:raise RuntimeError("Replacement owner failed")
            time.sleep(.3)
    fd=os.pidfd_open(driver["pid"])
    try:
        if process(driver["pid"],"acceptance_driver.py")!=driver:raise RuntimeError("Driver changed")
        while (step:=latest())<=first:
            if (run.parent/"outcome.json").is_file():raise RuntimeError("Driver already exited")
            time.sleep(1)
        if step>=SORTING_STEPS:return
        request=root/"recompute-request.json"
        scratch=request.with_suffix(".pending")
        scratch.write_text(json.dumps({"step":step,"requested":"apply the verified activation retention to action expert"}))
        scratch.replace(request)
        signal.pidfd_send_signal(fd,signal.SIGTERM)
        (STATE/"action-activation-handoff.json").write_text(json.dumps(dict(checkpoint=step,old=owner,
               successor=successor,driver=driver,cards=[5,6],namespace=ident["namespace"])))
        print("Saved checkpoint",step,"and handed off the exact driver.",flush=True)
    finally:os.close(fd)
if __name__=="__main__":
    main()
