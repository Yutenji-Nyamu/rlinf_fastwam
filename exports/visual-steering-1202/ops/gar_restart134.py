"""Restart the failed pre-update GAR handoff, then return to the original queue."""
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import time
from gar_guided126 import (ATTEMPT, B, ENV, GAR, LOCKS, OLD, OPS, PREVIOUS, PRIOR,
                           PY, ROOT, STATE, SWITCH, lock, read, run, save)
from gar_shared_entry130 import WORK


def ready():
    state = read(STATE / "queue.json")
    assert (state["phase"], state["stage"], state["cards"], state["target"]) == (
        "guided", "gar_training", [5, 6], 50000)
    assert not (Path("/proc") / str(state["pid"])).exists()
    selected = read(GAR / "raw-selection/selected.json")
    assert state["parent"] == selected["checkpoint"] and selected["step"] == 50000
    folder = Path(state["directory"])
    assert folder.name == "gar117-guided" and not (folder / "retention118.json").exists()
    assert not list(folder.glob("checkpoints/global_step_*"))
    last = max(folder.glob("launches/*/driver.log"))
    outcome = read(last.parent / "outcome.json")
    assert outcome["cleanup_completed"] and outcome["exit_code"] != 0
    assert "Unexpected joint-layer forward calls: Counter()" in last.read_text()
    assert not (GAR / "finished.json").exists() and not (WORK / "returned.json").exists()
    assert read(PREVIOUS / "size_complete.json")["step"] == 9000
    assert read(WORK / "parity.json")["enable"]
    assert not subprocess.check_output(["nvidia-smi", "-i", "5,6", "--query-compute-apps=pid",
                                        "--format=csv,noheader"]).strip()


def resume():
    with ExitStack() as ownership:
        for path in (*LOCKS, ROOT / "handoff.lock"):
            lock(ownership.enter_context(path.open("a")))
        ready()
        print(time.ctime(), "guided from autonomous 50k, cold first forward", flush=True)
        run("gar_restart134.py", "train", GAR / "run.log")
        assert (GAR / "finished.json").is_file()
    with (STATE / "cabinet-controller.log").open("ab") as log:
        proc = subprocess.Popen([PY, "-uB", str(OPS / "size_experiment_queue.py")], cwd=B, env=ENV,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    receipt = dict(pid=proc.pid, time=time.time(), checkpoint=str(PREVIOUS))
    for folder in (ATTEMPT, SWITCH, GAR / "speed123", GAR / "speed125", PRIOR, ROOT, WORK):
        save(folder / "returned.json", receipt)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    if sys.argv[1:] == ["check"]:
        ready()
    elif sys.argv[1:] == ["resume"]:
        resume()
    elif sys.argv[1:] == ["train"]:
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,6"
        from gar_shared_entry130 import go
        go(50000)
    else:
        raise SystemExit("gar_restart134.py check|resume")
