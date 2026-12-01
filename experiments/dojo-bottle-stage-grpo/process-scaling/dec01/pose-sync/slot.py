"""Take one completed ordinary Dojo update, then give GPUs 5/6 back to their owner."""
import fcntl
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
PRELUDE = ROOT.parent / "dojo-reset-prelude56"
PHYSX = ROOT.parent / "dojo-physx-buffer56"
FORMAL = Path.home() / "deployment-20261130/bottle-stage256-56"


def load_queue():
    source = (PHYSX / "queue_ab.py").read_text()
    old = 'str(study/"physx_job.py")'
    if source.count(old) != 1:
        raise ValueError("Unexpected pair-owner hook")
    source = source.replace(old, 'str(study/"pose_job.py")')
    # The dispatch is a fresh Python process; it needs the original queue helpers too.
    old = "from physx_job import read,save"
    if source.count(old) != 1:
        raise ValueError("Unexpected queue helper import")
    source = source.replace(old, f"sys.path.append({str(PHYSX)!r})\n" + old)
    dispatcher = ROOT / "queue_ab.py"
    compile(source, str(dispatcher), "exec")
    dispatcher.write_text(source)
    sys.path.insert(0, str(ROOT))
    import queue_ab

    if queue_ab.formal != FORMAL or queue_ab.q.plan["gpus"] != [5, 6] or queue_ab.q.plan["task"] != "put_bottles_into_dustbin":
        raise ValueError("The current owner is not the formal Dojo bottle run on 5/6")
    # This reader predates the measured 64-lane setting. Keep its process, UUID and file checks.
    reader = queue_ab.q.actual_routes
    old = 'row["num_envs"]==32'
    code = inspect.getsource(reader)
    if code.count(old) == 1:
        scope = {}
        exec(compile(code.replace(old, 'row["num_envs"] in (32,64)'), "<selected width>", "exec"), reader.__globals__, scope)
        queue_ab.q.actual_routes = scope["actual_routes"]
    return queue_ab


def existing_dispatch():
    receipt = ROOT / "dispatch-pid.json"
    if receipt.exists():
        pid = json.loads(receipt.read_bytes())["pid"]
        try:
            cmd = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            return None
        if os.fsencode(ROOT / "queue_ab.py") in cmd and b"dispatch" in cmd:
            return pid
    return None


def arm():
    with (ROOT / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (PRELUDE / "released.json").is_file():
            raise RuntimeError("The camera comparison still holds the pair")
        queue = load_queue()
        response = dict(current=queue.latest())
        if (ROOT / "queued.json").exists():
            response["queued"] = queue.read(ROOT / "queued.json")
            pid = existing_dispatch()
            if (ROOT / "started.json").exists() or pid:
                response.update(dispatch_pid=pid, started=(ROOT/"started.json").exists(), released=(ROOT/"released.json").exists())
                return response
        routes = queue.q.actual_routes()
        launcher = Path(routes["launcher"])
        source = launcher.read_text()
        if source.count(queue.marker) != 1:
            raise ValueError("Cannot identify the formal pair handoff")
        # A previous failed dispatch may have armed the hook without ever entering the trial.
        # Preserve that receipt and wait for the newly chosen checkpoint.
        for name in ("ready.json","dispatch-error.txt"):
            orphan=ROOT/name
            if orphan.is_file():
                orphan.replace(ROOT/("previous-"+name))
        if queue.hook not in source:
            queue.replace_file(launcher, source.replace(queue.marker, queue.hook + queue.marker, 1))
        queue.save(ROOT / "routes.json", routes)
        previous = queue.read(PRELUDE / "ready.json")["step"]
        step = max(queue.latest(), previous) + 1
        if step % 10 == 0:
            step += 1
        receipt = dict(step=step, time=time.time())
        queue.save(ROOT / "queued.json", receipt)
        with (ROOT / "dispatch.log").open("a") as log:
            process = subprocess.Popen([sys.executable, "-uB", str(ROOT / "queue_ab.py"), "dispatch"],
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        queue.save(ROOT / "dispatch-pid.json", {"pid":process.pid})
        return dict(queued=receipt, current=queue.latest(), dispatch_pid=process.pid, after_camera_checkpoint=previous)


if __name__ == "__main__":
    print(json.dumps(arm()))
