"""Stage the isolated study, check its CPU path, and use the active pair's checkpoint queue."""
import json
import os
from pathlib import Path
import subprocess
import sys


def submit(files):
    study = Path.home()/"deployment-20261201/dojo-pose-policy56"
    study.mkdir(exist_ok=True)
    checked = None
    if not (study/"queued.json").exists():
        for name, body in files.items():
            if Path(name).name != name or not name.endswith(".py"):
                raise ValueError(name)
            compile(body, name, "exec")
        for name, body in files.items():
            target = study/name
            temp = target.with_suffix(f".{os.getpid()}.tmp")
            temp.write_text(body)
            os.replace(temp,target)
        checked = subprocess.check_output([sys.executable,"-B",str(study/"check_job.py")],cwd=study,text=True)
    report = json.loads(subprocess.check_output([sys.executable,"-B",str(study/"slot.py")],cwd=study,text=True))
    if checked is not None:
        report["source_check"] = checked.strip()
    return report
