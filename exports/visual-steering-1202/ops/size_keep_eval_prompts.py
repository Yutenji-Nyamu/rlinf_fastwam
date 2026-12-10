"""Preserve the lightweight inference tables while full Muon resume files rotate."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from size_runtime import OUT
from size_official_cohort import read, save

JOB = OUT / "training/prompt-task-256-cspd-muon"
TARGET = 50_000


def start():
    with (JOB / "eval-prompt-retention.log").open("ab") as log:
        subprocess.Popen([sys.executable, "-uB", __file__], stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True,
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


def preserve():
    archive = JOB / "evaluation-weights"
    archive.mkdir(exist_ok=True)
    if archive.stat().st_dev != Path("/data").stat().st_dev:
        raise RuntimeError("Muon evaluation tables belong on the fast volume")
    with (archive / ".retention.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        saved = {int(p.parent.name[12:]) for p in archive.glob("global_step_*/inference-only.json")}
        while True:
            for marker in sorted((JOB / "checkpoints").glob("global_step_*/size_complete.json")):
                source = marker.parent
                step = int(source.name[12:])
                if step < 500 or step in saved:
                    continue
                dest = archive / source.name
                dest.mkdir(exist_ok=True)
                for name in ("size_prompt.pt", "size_policy.json"):
                    target = dest / name
                    if not target.exists():
                        try:
                            os.link(source / name, target)
                        except OSError:
                            # The rolling checkpoint can be an archive symlink after restart.
                            import shutil
                            tmp = target.with_suffix(".copying")
                            shutil.copyfile(source / name, tmp)
                            tmp.replace(target)
                save(dest / "inference-only.json", dict(step=step, source=str(source)))
                saved.add(step)
            if TARGET in saved:
                return
            time.sleep(15)


if __name__ == "__main__":
    preserve()
