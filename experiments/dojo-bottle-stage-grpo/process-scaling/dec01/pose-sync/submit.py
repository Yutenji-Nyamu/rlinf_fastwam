"""Install the measured-pose comparison and register its single checkpoint slot."""
import json
import os
from pathlib import Path
import subprocess
import sys


def submit(files):
    base = Path.home() / "deployment-20261201/dojo-pose-sync56"
    base.mkdir(exist_ok=True)
    # An already registered comparison keeps its deployed sources, even on a repeat submission.
    if not (base/"queued.json").exists():
        for name, body in files.items():
            if Path(name).name != name or not name.endswith(".py"):
                raise ValueError(name)
            compile(body, name, "exec")
        for name, body in files.items():
            target = base/name
            tmp = target.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(body)
            os.replace(tmp, target)
        check = subprocess.check_output([sys.executable, "-B", str(base/"check_pose.py")], text=True, cwd=base)
    else:
        check = None
    report = json.loads(subprocess.check_output([sys.executable, "-B", str(base/"slot.py")], text=True, cwd=base))
    if check is not None:
        report["source_check"] = check.strip()
    return report
