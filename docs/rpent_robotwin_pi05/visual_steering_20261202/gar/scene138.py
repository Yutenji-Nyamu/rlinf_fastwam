"""Single verified slot-3 save, one gar_scene135 comparison, then return to the original owner."""
import json
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from gar_guard130e import bounded
from gar_priority117 import B, ENV, OPS, PY, STATE, ended, identify, lock, read, save, status
from timing137_gate import probe

WORK = STATE / "cabinet-priority/gar117/scene138"
JOB = "slot3-grasp-256-adamw"
LOG = STATE / "cabinet-controller.log"
TARGET = 28000
TEST = OPS / "gar_scene135.py"


def checkpoint(job, step):
    folder = job / "checkpoints" / f"global_step_{step}"
    meta = read(folder / "size_complete.json")
    assert (meta["step"], meta["stage"]) == (step, JOB)
    assert read(folder / "size_policy.json")["step"] == step
    for part in ("size_prompt.pt", "prompt-rank-0.pt", "prompt-rank-1.pt"):
        assert (folder / part).stat().st_size > 0
    return folder


def active(identity):
    current = read(STATE / "queue.json")
    assert [current[k] for k in ("stage","phase","slot","target","task")] == [
        "cabinet_training","grasp",3,30000,"put_object_cabinet"]
    job = Path(current["directory"])
    assert job.name == JOB and job.parent.name == "cabinet-clean-192"
    stage = current["pid"]
    mid, s = identify(stage, [PY,"-uB",OPS/"cabinet_stages.py"], LOG)
    top, m = identify(mid, [PY,"-uB",OPS/"cabinet_priority.py"], LOG)
    parent, t = identify(top, [PY,"-uB",OPS/"size_experiment_queue.py"], LOG)
    assert parent == 1
    assert STATE/"owner.lock" in {f.resolve() for f in (Path("/proc") / str(top) / "fd").iterdir()}
    launch = max(job.glob("launches/*/driver-identity.json")).parent
    info = read(launch / "driver-identity.json")
    assert (info["uid"], info["steps"], info["physical_gpus"], info["namespace"]) == (
        os.getuid(), 30000, [5,6], "VisualSteeringSftCabinet")
    cmd = [PY, "-uB", B/"training/acceptance_driver.py", "--config-dir", launch, "--config-name",
           "size_ranking", "--runtime", B/"rlinf", "--receipt-dir", launch, "--namespace", info["namespace"]]
    assert identify(info["pid"], cmd, launch/"driver.log") == (stage, info["start"])
    assert identity == [[info["pid"],info["start"]],[stage,s],[mid,m],[top,t]]
    assert read(STATE / "grpo-handoff.json")["state"] == "paused"
    assert (STATE/"expand-to-192.json").is_file() and (STATE/"cabinet-priority/request.json").is_file()
    assert not (STATE/"sorting-performance-request.json").exists()
    assert TEST.is_file() and ENV["CUDA_VISIBLE_DEVICES"] == "5,6"
    for card, path in [(5, B/"graphics-scope/scope.json"), (6, STATE/"scope-g6.json")]:
        scope = read(path)
        assert int(scope["physical_gpu"]) == card
        assert all(Path(scope[k]).is_file() for k in ("marker_path","profile_path"))
    return job, launch


def latest(job):
    return max(int(p.parent.name[12:]) for p in job.glob("checkpoints/global_step_*/size_complete.json"))


def last_update(launch):
    with (launch/"driver.log").open("rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size - 131072))
        matches = re.findall(rb"(\d+)/30000\b[^\n\r]*?train/loss=([.\deE+-]+)", f.read())
    return int(matches[-1][0]) if matches else 0


def resume():
    with LOG.open("ab") as log:
        new = subprocess.Popen([PY,"-uB",str(OPS/"size_experiment_queue.py")], cwd=B, env=ENV,
                               stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               start_new_session=True)
    save(WORK/"returned.json", dict(time=time.time(), pid=new.pid, checkpoint=TARGET))
    print(time.ctime(), "owner restarted", new.pid, flush=True)


def compare(job):
    work = WORK / "real"
    work.mkdir()
    status("scene138", task="put_object_cabinet", phase="reset", cards=[5,6], resume=TARGET)

    def eligible():
        s = read(STATE/"queue.json")
        return (s["pid"], s["stage"], s["cards"], latest(job)) == (os.getpid(),"scene138",[5,6],TARGET)

    def run(seconds):
        save(WORK/"begin.json", dict(time=time.time(), seconds=seconds))
        return bounded([PY, "-Bu", str(TEST), "run", str(work)], seconds)

    result = probe(eligible, run)
    save(WORK/"exit.json", dict(result, time=time.time()))
    print(time.ctime(), result, flush=True)


def main(mode, identity):
    if not __debug__ or mode not in ("check","arm"):
        raise SystemExit(2)
    job, launch = active(identity)
    assert latest(job) == TARGET-500 and TARGET-500 <= last_update(launch) < TARGET
    checkpoint(job, TARGET-500)
    assert not (WORK/"request.json").exists()
    print(time.ctime(), mode, last_update(launch), "next", TARGET, flush=True)
    if mode == "check":
        return
    with ExitStack() as stack:
        lock(stack.enter_context((WORK/"handoff.lock").open("a")))
        handles = [os.pidfd_open(pid) for pid, _ in identity]
        for h in handles:
            stack.callback(os.close, h)
        driver = handles[0]
        assert active(identity) == (job, launch) and not any(map(ended,handles))
        with (WORK/"request.json").open("x") as f:
            json.dump(dict(identity=identity, target=TARGET, controller=os.getpid(), time=time.time()), f)
        while not (job/"checkpoints"/f"global_step_{TARGET}"/"size_complete.json").is_file():
            assert not ended(driver, 300) and not any(map(ended, handles[1:]))
        folder = checkpoint(job, TARGET)
        for _ in range(60):
            if last_update(launch) >= TARGET:
                break
            assert not ended(driver, 100)
        assert last_update(launch) == TARGET and latest(job) == TARGET
        assert active(identity) == (job, launch) and not any(map(ended,handles))
        save(WORK/"saved.json", dict(time=time.time(), step=TARGET,
                                     marker=(folder/"size_complete.json").stat().st_mtime))
        signal.pidfd_send_signal(driver, signal.SIGTERM)
        print(time.ctime(), "checkpoint verified, requested normal driver cleanup", flush=True)
        if not ended(driver, 155000):
            print("Waiting for original driver. No other signals.", flush=True)
            while not ended(driver, 5000):
                pass
        for parent in handles[1:]:
            while not ended(parent, 5000):
                pass
        with (STATE/"owner.lock").open("a") as owner:
            lock(owner)
            try:
                assert read(launch/"outcome.json")["cleanup_completed"]
                assert latest(job) == TARGET and checkpoint(job, TARGET) == folder
                save(WORK/"clean.json", dict(time=time.time(), step=TARGET))
                compare(job)
            finally:
                owner.close()
                resume()


if __name__ == "__main__":
    main(sys.argv[1], json.loads(sys.argv[2]))
