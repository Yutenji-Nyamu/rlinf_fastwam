"""Insert one bounded speed probe at a new reopen113 save, then continue queue 118."""
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from gar_priority117 import (ATTEMPT, B, ENV, GAR, JOB, OLD, OPS, PREVIOUS, PY, STATE,
                             check_save, ended, identify, latest, lock, read, run, save, status)
from gar_priority118 import SWITCH, complete, latest as gar_latest

PREFIX = sys.argv[1:] in (["check-prefix"], ["arm-prefix"])
PRIOR = GAR / ("speed125" if PREFIX else "speed123")
ROOT = GAR / ("prefix125" if PREFIX else "speed125")
PROBE = GAR / "layers123"
LOCKS = (STATE / "owner.lock", OLD / "handoff.lock", GAR / "handoff.lock", SWITCH / "handoff.lock", GAR / "speed123/handoff.lock")
if PREFIX:
    LOCKS += (PRIOR / "handoff.lock",)


def active():
    state = read(STATE / "queue.json")
    assert (state["stage"], state["phase"], state["slot"], state["target"], state["directory"]) == (
        "cabinet_training", "reopen113", 2, 30000, str(JOB))
    child = state["pid"]
    parent, cs = identify(child, [PY, "-Bu", OPS / "cabinet_train113.py", "reopen"], OLD / "joint.log")
    script = "gar_speed_handoff125.py" if PREFIX else "gar_speed_handoff123.py"
    pp, ps = identify(parent, ["python3", "-Bu", OPS / script, "arm"], PRIOR / "handoff.log")
    request = read(SWITCH / "request.json")
    assert pp == 1 and parent == read(PRIOR / "request.json")["controller"]
    assert read(PRIOR / "resuming.json")["controller"] == parent
    assert read(PROBE / "request.json")["cards"] == [5, 6]
    if PREFIX:
        assert read(PRIOR / "resuming.json")["target"] == 25500
        assert read(PRIOR / "catch125/raw/outcome.json")["cleanup_completed"]
        assert all(read(PROBE / f"raw/restore-rank-{i}.json")["equal"] for i in range(2))
    else:
        assert not (PROBE / "started.json").exists()
    assert set(LOCKS) <= {p.resolve() for p in (Path("/proc") / str(parent) / "fd").iterdir()}
    assert not any(p.exists() for p in (SWITCH / "returned.json", ATTEMPT / "returned.json",
                                       OLD / "selected-joint.json", OLD / "finished.json", GAR / "finished.json"))
    assert read(PREVIOUS / "size_complete.json")["step"] == 9000
    assert Path(read(OLD / "selected-prevent.json")["prevent"]).name == "global_step_22500"
    assert gar_latest() == request["target"]
    assert str(complete(request["target"])) == read(GAR / "returned.json")["resume"]
    launch = max(JOB.glob("launches/*/driver-identity.json")).parent
    info = read(launch / "driver-identity.json")
    assert info["physical_gpus"] == [5, 6] and info["namespace"] == "VisualSteeringSftCabinet"
    assert info["uid"] == os.getuid() and info["steps"] == 30000
    cmd = [PY, "-uB", B / "training/acceptance_driver.py", "--config-dir", launch, "--config-name",
           "size_ranking", "--runtime", B / "rlinf", "--receipt-dir", launch, "--namespace", info["namespace"]]
    assert identify(info["pid"], cmd, launch / "driver.log") == (child, info["start"])
    return dict(parent=parent, child=child, driver=info["pid"], starts=[ps, cs, info["start"]],
                launch=str(launch), gar_step=request["target"])


def probe(target, ids):
    # The probe owns its deadlines and waits for its own acceptance_driver cleanup.
    # An outer subprocess timeout would kill that supervisor before it could drain.
    try:
        assert read(Path(ids["launch"]) / "outcome.json")["cleanup_completed"]
        assert latest() == target
        status("gar_speed125", cards=[5, 6], directory=str(ROOT), return_to=str(check_save(target)))
        run("gar_speed123.py", "prefix" if PREFIX else "early", ROOT / "probe.log")
        save(ROOT / "probe-returned.json", dict(time=time.time(), target=target))
    except Exception as error:
        traceback.print_exc()
        save(ROOT / "probe-error.json", dict(time=time.time(), error=repr(error), target=target))


def resume(target, gar_step):
    print(time.ctime(), "resume reopen113", check_save(target), flush=True)
    assert latest() == target
    save(ROOT / "resuming.json", dict(time=time.time(), target=target, controller=os.getpid()))
    status("cabinet_training", phase="reopen113", resume=target, cards=[5, 6], next="gar")
    run("cabinet_train113.py", "reopen", OLD / "joint.log")
    assert (OLD / "selected-joint.json").is_file()
    raw = complete(gar_step)
    assert gar_latest() == gar_step and str(raw) == read(GAR / "returned.json")["resume"]
    save(OLD / "finished.json", dict(time=time.time(), return_to=str(raw)))
    run("gar_train117.py", "run", GAR / "run.log")
    assert (GAR / "finished.json").is_file()


def handoff(mode):
    ids = active()
    step = latest()
    check_save(step)
    target = step + 500
    assert step % 500 == 0 and target < 30000
    assert (OPS / "gar_speed123.py").is_file()
    assert not (ROOT / "request.json").exists()
    print(time.ctime(), mode, ids, "new save", target, flush=True)
    if PREFIX:
        assert target == 26000
    if mode.startswith("check"):
        return
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "handoff.lock").open("a") as guard, ExitStack() as handles:
        lock(guard)
        assert not (ROOT / "request.json").exists()
        fds = [os.pidfd_open(ids[key]) for key in ("parent", "child", "driver")]
        for fd in fds:
            handles.callback(os.close, fd)
        top, child, driver = fds
        assert active() == ids and not any(map(ended, fds))
        save(ROOT / "request.json", dict(**ids, target=target, time=time.time(), controller=os.getpid()))
        while latest() < target:
            if ended(driver, 500) or ended(child) or ended(top):
                raise RuntimeError("Right-hand training changed before save")
        print(time.ctime(), "saved", check_save(target), flush=True)
        assert latest() == target and active() == ids and not any(map(ended, fds))
        # 113 raises on a nonzero driver exit. 123 uses run(check=True) and has
        # no automatic return on failure. Let both unwind and release their locks.
        signal.pidfd_send_signal(driver, signal.SIGTERM)
        assert ended(driver, 155000) and ended(child, 30000) and ended(top, 30000)
        with ExitStack() as ownership:
            for path in LOCKS:
                lock(ownership.enter_context(path.open("a")))
            try:
                probe(target, ids)
            finally:
                resume(target, ids["gar_step"])
        with (STATE / "cabinet-controller.log").open("ab") as log:
            proc = subprocess.Popen([PY, "-uB", str(OPS / "size_experiment_queue.py")], cwd=B, env=ENV,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        receipt = dict(pid=proc.pid, time=time.time(), checkpoint=str(PREVIOUS))
        save(ATTEMPT / "returned.json", receipt)
        save(SWITCH / "returned.json", receipt)
        if PREFIX:
            save(GAR / "speed123/returned.json", receipt)
        save(PRIOR / "returned.json", receipt)
        save(ROOT / "returned.json", receipt)


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["check"], ["arm"], ["check-prefix"], ["arm-prefix"]):
        raise SystemExit("python3 -Bu ops/gar_speed_handoff125.py check|arm|check-prefix|arm-prefix")
    handoff(sys.argv[1])
