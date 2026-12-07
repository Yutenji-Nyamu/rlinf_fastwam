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


def pause_base_feedback():
    meta=json.loads(REQUEST.read_bytes())
    owner=meta["previous"]["pid"]
    if process(owner,"size_experiment_queue.py")!=meta["previous"] or process(
            meta["successor"]["pid"],Path(__file__).name)!=meta["successor"]:
        raise RuntimeError("The waiting successor or owner changed")
    state=json.loads((STATE/"queue.json").read_bytes())
    base=OUT/"feedback/base"
    if state.get("pid")!=owner or state.get("stage")!="evaluation_feedback" or state.get("directory")!=str(base):
        raise RuntimeError("Only the superseded baseline recovery phase can be interrupted")

    def children(pid):
        tasks=Path(f"/proc/{pid}/task")
        return {int(s) for entry in tasks.glob("*/children") for s in entry.read_text().split()}

    def argv(pid):
        return Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")

    controllers=[pid for pid in children(owner) if str(B/"ops/size_feedback_round.py") in argv(pid)
                 and argv(pid)[-4:]==["base",str(OUT/"evaluation96/seeds-formal.json"),"A","B"]]
    if len(controllers)!=1:
        raise RuntimeError(f"Unexpected baseline controllers: {controllers}")
    controller=controllers[0]
    handle=os.pidfd_open(controller)
    workers=[]
    try:
        signal.pidfd_send_signal(handle,signal.SIGSTOP)
        for _ in range(100):
            if Path(f"/proc/{controller}/stat").read_text().rsplit(")",1)[1].split()[0]=="T":
                break
            time.sleep(.02)
        else:
            raise RuntimeError("Controller could not be paused")
        for pid in children(controller):
            with_path=argv(pid)
            if not with_path:
                continue
            if (str(B/"ops/size_dev_recovery.py") not in with_path or "--worker" not in with_path or
                    with_path[with_path.index("--worker")+1]!="native" or children(pid)):
                raise RuntimeError(f"Child {pid} is outside the individual native recoveries")
            source=Path(with_path[with_path.index("--dev")+1]).resolve()
            folder=Path(with_path[with_path.index("--output")+1]).resolve()
            if (not source.is_relative_to(OUT/"evaluation96/base/formal") or
                    not folder.is_relative_to(OUT/"feedback/cases")):
                raise RuntimeError("Recovery directories changed")
            workers.append((os.pidfd_open(pid),dict(pid=pid,source=str(source),attempt=str(folder))))
        (base/"priority-pause.json").write_text(json.dumps({"time":time.time(),"interrupted":[w for _,w in workers]}))
        for fd,_ in workers:
            try:
                signal.pidfd_send_signal(fd,signal.SIGTERM)
            except ProcessLookupError:
                pass
        signal.pidfd_send_signal(handle,signal.SIGTERM)
    finally:
        for fd,_ in workers:
            os.close(fd)
        try:
            signal.pidfd_send_signal(handle,signal.SIGCONT)
        except ProcessLookupError:
            pass
        os.close(handle)
    print(json.dumps(dict(paused=len(workers),successor=meta["successor"])))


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
    if sys.argv[1:]==["--pause-base-feedback"]:
        pause_base_feedback()
        raise SystemExit(0)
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
