"""Run all drawer phases before returning to the suspended sorting queue."""
import subprocess
import time
import size_experiment_queue as q
from cabinet_experiment import BANK, DIR, TASK, read, save, screen

ROOT = q.STATE/"cabinet-priority"

def main():
    controlled=ROOT/"controlled-73"
    if (controlled/"request.json").is_file() and not (controlled/"complete.json").exists():
        subprocess.run([q.PY,"-uB",str(q.OPS/"cabinet_sweep73.py")],cwd=q.B,check=True)
    recovery=ROOT/"regrasp-v1"
    if (recovery/"start.json").exists() and not (recovery/"complete.json").exists():
        subprocess.run([q.PY,"-uB",str(q.OPS/"cabinet_regrasp_experiment.py")],cwd=q.B,check=True)
    extension=recovery/"extend-50k"
    if (extension/"request.json").is_file() and not (extension/"complete.json").exists():
        subprocess.run([q.PY,"-uB",str(q.OPS/"cabinet_regrasp_experiment.py"),"--continue-50k"],cwd=q.B,check=True)
    center=ROOT/"recenter-v1"
    if (center/"start.json").exists() and not (center/"complete.json").exists():
        subprocess.run([q.PY,"-uB",str(q.OPS/"cabinet_recenter_experiment.py")],cwd=q.B,check=True)
    if (ROOT/"complete.json").exists():
        return
    DIR.mkdir(parents=True,exist_ok=True)
    q.status("cabinet_cohort",task=TASK,target=192,directory=str(DIR))
    started=time.time()
    bank=screen()
    if not (ROOT/"screening.json").exists():
        save(ROOT/"screening.json",dict(seconds=time.time()-started,protocol=bank["sha256"],
            passed=len(bank["seeds"]), rejected=len(bank["rejected"])))
    q.evaluate("cabinet-base"+q.CABINET_PROTOCOL,q.BASE,"A","formal")
    subprocess.run([q.PY,"-uB",str(q.OPS/"cabinet_stages.py")],cwd=q.B,check=True)

if __name__=="__main__":
    main()
