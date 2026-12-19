"""At a complete GAR save put right-hand recovery ahead of GAR and the old marker queue."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from gar_priority117 import (ATTEMPT, B, ENV, GAR, JOB, OLD, OPS, PREVIOUS, PY, STATE,
                             check_save, ended, identify, lock, read, run, save, status)

RAW = JOB.parent / "gar117-raw"
SWITCH = GAR / "recovery118"


def active():
    state = read(STATE / "queue.json")
    assert (state["stage"], state["phase"], state["directory"], state["cards"]) == (
        "gar_training", "raw", str(RAW), [5, 6])
    child = state["pid"]
    parent, cs = identify(child, [PY, "-Bu", OPS / "gar_train117.py", "run"], GAR / "run.log")
    pp, ps = identify(parent, ["python3", "-Bu", OPS / "gar_priority117.py", "arm"], GAR / "handoff.log")
    assert pp == 1 and read(GAR / "handoff.json")["controller"] == parent
    assert not (GAR / "returned.json").exists() and not (OLD / "selected-joint.json").exists()
    proc = Path("/proc") / str(parent)
    masks = [int(line.split()[1], 16) for line in (proc / "status").read_text().splitlines()
             if line.startswith(("SigBlk:", "SigIgn:", "SigCgt:"))]
    assert len(masks) == 3 and not any(mask & (1 << (signal.SIGTERM - 1)) for mask in masks)
    assert {STATE / "owner.lock", OLD / "handoff.lock", GAR / "handoff.lock"} <= {
        f.resolve() for f in (proc / "fd").iterdir()}
    launch = max(RAW.glob("launches/*/driver-identity.json")).parent
    info = read(launch / "driver-identity.json")
    assert info["physical_gpus"] == [5, 6] and info["namespace"] == "VisualSteeringSftGAR117"
    assert info["uid"] == os.getuid() and info["steps"] == 50000
    cmd = [PY, "-Bu", launch / "acceptance_driver.py", "--config-dir", launch, "--config-name",
           "size_ranking", "--runtime", B / "rlinf", "--receipt-dir", launch, "--namespace", info["namespace"]]
    assert identify(info["pid"], cmd, launch / "driver.log") == (child, info["start"])
    check_save(8000)
    assert read(PREVIOUS / "size_complete.json")["step"] == 9000
    assert Path(read(OLD / "selected-prevent.json")["prevent"]).name == "global_step_22500"
    return dict(parent=parent, child=child, driver=info["pid"], starts=[ps, cs, info["start"]], run=str(launch))


def latest():
    return max(int(p.parent.name[12:]) for p in RAW.glob("checkpoints/global_step_*/size_complete.json"))


def complete(step):
    folder = RAW / "checkpoints" / f"global_step_{step}"
    assert read(folder / "size_complete.json")["step"] == step
    meta = read(folder / "size_policy.json")
    assert meta["step"] == step and meta["kind"] == "full" and not meta["gar_guided"]
    assert (folder / "actor/model_state_dict/full_weights.pt").stat().st_size > 0
    for rank in (0, 1):
        assert (folder / f"actor/local_shard_checkpoint/checkpoint_rank_{rank}.pt").stat().st_size > 0
    return folder


def change(mode):
    ids = active()
    step = latest()
    complete(step)
    target = step + 500
    assert step % 500 == 0 and target < 50000
    print(time.ctime(), mode, ids, "target", target, flush=True)
    if mode == "check":
        return
    SWITCH.mkdir(exist_ok=True)
    with (SWITCH / "handoff.lock").open("a") as guard:
        lock(guard)
        top, child, driver = handles = [os.pidfd_open(ids[k]) for k in ("parent", "child", "driver")]
        assert active() == ids and not any(map(ended, handles))
        save(SWITCH / "request.json", dict(**ids, target=target, controller=os.getpid(), time=time.time()))
        while latest() < target:
            if ended(driver, 500) or ended(child) or ended(top):
                raise RuntimeError("Queue changed before save")
        # size_policy receives its GAR-specific metadata just after the FSDP marker.
        time.sleep(1)
        resume = complete(target)
        assert active() == ids and latest() == target and not any(map(ended, handles))
        print(time.ctime(), "saved", resume, flush=True)
        signal.pidfd_send_signal(top, signal.SIGTERM)
        assert ended(top, 15000)
        with (STATE / "owner.lock").open("a") as owner, (OLD / "handoff.lock").open("a") as old, \
                (GAR / "handoff.lock").open("a") as gar:
            for f in (owner, old, gar):
                lock(f)
            signal.pidfd_send_signal(driver, signal.SIGTERM)
            assert ended(driver, 155000) and ended(child, 30000)
            assert read(Path(ids["run"]) / "outcome.json")["cleanup_completed"]
            assert complete(target) == resume and latest() == target
            save(GAR / "returned.json", dict(time=time.time(), checkpoint=str(check_save(8000)), resume=str(resume)))
            status("cabinet_training", phase="reopen113", resume=8000, cards=[5, 6], next="gar")
            run("cabinet_train113.py", "reopen", OLD / "joint.log")
            assert (OLD / "selected-joint.json").is_file()
            save(OLD / "finished.json", dict(time=time.time(), return_to=str(resume)))
            assert complete(target) == resume and latest() == target
            run("gar_train117.py", "run", GAR / "run.log")
            assert (GAR / "finished.json").is_file()
        with (STATE / "cabinet-controller.log").open("ab") as out:
            proc = subprocess.Popen([PY, "-uB", str(OPS / "size_experiment_queue.py")], cwd=B, env=ENV,
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        save(ATTEMPT / "returned.json", dict(pid=proc.pid, time=time.time()))
        save(SWITCH / "returned.json", dict(pid=proc.pid, time=time.time(), checkpoint=str(PREVIOUS)))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["check"], ["arm"]):
        raise SystemExit("python3 -Bu ops/gar_priority118.py check|arm")
    change(sys.argv[1])
