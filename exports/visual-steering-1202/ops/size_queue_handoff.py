"""Upgrade a running size owner at a completed A/B boundary, preserving both GPUs' work."""
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time

from size_runtime import B, OUT

STATE=B/"size-ranking-1207"
REQUEST=STATE/"owner-upgrade.json"


def process(pid,script):
    proc=Path(f"/proc/{pid}")
    if proc.stat().st_uid!=os.getuid() or not any(Path(os.fsdecode(c)).name==script
        for c in (proc/"cmdline").read_bytes().split(b"\0") if c):
        raise ValueError("Unexpected queue process")
    return dict(pid=pid,start=(proc/"stat").read_text().rsplit(")",1)[1].split()[19])


def retiring_parent():
    if not REQUEST.is_file():
        return False
    r=json.loads(REQUEST.read_bytes())
    if os.getppid()!=r["previous"]["pid"]:
        return False
    try:
        return (process(os.getppid(),"size_experiment_queue.py")==r["previous"] and
                process(r["successor"]["pid"],Path(__file__).name)==r["successor"])
    except (OSError,ValueError):
        return False


def yield_after_pair(formal):
    return formal.resolve()==OUT/"evaluation/base/formal" and retiring_parent()


def retire_legacy_episodes(loss_handoff=False):
    """Retire only the named obsolete wave, with its successor waiting on the owner lock."""
    meta=json.loads(REQUEST.read_bytes())
    old=meta["previous"]["pid"]
    if process(old,"size_experiment_queue.py")!=meta["previous"] or process(
            meta["successor"]["pid"],Path(__file__).name)!=meta["successor"]:
        raise RuntimeError("Owner identity changed")
    path=(OUT/"evaluation96/single-task/formal/A" if loss_handoff else OUT/"evaluation/base/formal/B")
    branch="A" if loss_handoff else "B"
    state=json.loads((STATE/"queue.json").read_bytes())
    if state.get("pid")!=old or Path(state.get("directory",""))!=path:
        raise RuntimeError("Retiring owner is no longer running the specified superseded wave")
    stopped=[]
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid!=os.getuid():
                continue
            argv=(proc/"cmdline").read_bytes().decode(errors="replace").split("\0")
            if str(B/"inference/size_eval_episode.py") not in argv or "--output" not in argv:
                continue
            if argv[argv.index("--output")+1]!=str(path) or argv[argv.index("--condition")+1]!=branch:
                continue
            if loss_handoff and ("--checkpoint" not in argv or argv[argv.index("--checkpoint")+1]!=
                                 str(OUT/"training/raw/checkpoints/global_step_500")):
                continue
            with_parent=(proc/"stat").read_text().rsplit(")",1)[1].split()
            if int(with_parent[1])!=old:
                continue
            handle=os.pidfd_open(int(proc.name))
            try:
                if (proc/"stat").read_text().rsplit(")",1)[1].split()[19]!=with_parent[19]:
                    continue
                signal.pidfd_send_signal(handle,signal.SIGTERM)
                stopped.append(int(proc.name))
            finally:
                os.close(handle)
        except (FileNotFoundError, ProcessLookupError):
            continue
    print(json.dumps(dict(retired_legacy_episodes=stopped,old_owner=old,replacement=meta["successor"]["pid"])))


if __name__=="__main__":
    if sys.argv[1:] in (["--retire-legacy-episodes"],["--retire-superseded-raw500"]):
        retire_legacy_episodes(loss_handoff=sys.argv[1]=="--retire-superseded-raw500")
        raise SystemExit(0)
    queue=Path(__file__).with_name("size_experiment_queue.py")
    previous=process(int(sys.argv[1]),queue.name)
    with (STATE/"upgrade.lock").open("a") as upgrade:
        fcntl.flock(upgrade,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=dict(previous=previous,successor=process(os.getpid(),Path(__file__).name),time=time.time())
        pending=REQUEST.with_suffix(".partial")
        pending.write_text(json.dumps(receipt))
        pending.replace(REQUEST)
        with (STATE/"owner.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            REQUEST.replace(STATE/"owner-upgrade-complete.json")
        os.execv(sys.executable,[sys.executable,"-uB",str(queue)])
