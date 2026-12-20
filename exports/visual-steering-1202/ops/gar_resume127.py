"""Resume the saved 10k raw run after the loss collective failed. No preemption."""
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from gar_guided126 import (ATTEMPT, B, ENV, GAR, LOCKS, OLD, OPS, PREVIOUS, PRIOR,
                           PY, ROOT, STATE, SWITCH, complete, gar_latest, lock, read, run, save)


def ready():
    state = read(STATE / "queue.json")
    assert (state["stage"], state["phase"], state["cards"], state["target"]) == (
        "gar_training", "raw", [5, 6], 50000)
    assert not (Path("/proc") / str(state["pid"])).exists()
    job = Path(state["directory"])
    assert gar_latest() == 10000 and complete(10000).parents[1] == job
    assert read(complete(10000) / "size_policy.json")["gar_format"] == "gar-ae-125"
    last = max(job.glob("launches/*/driver.log"))
    outcome = read(last.parent / "outcome.json")
    assert outcome["cleanup_completed"] and outcome["exit_code"] != 0
    assert "No backend type associated with device type cpu" in last.read_text()
    assert read(OLD / "selected-joint.json")["success"] == 192 and (OLD / "finished.json").exists()
    assert read(PREVIOUS / "size_complete.json")["step"] == 9000
    assert not (GAR / "finished.json").exists() and not (ROOT / "returned.json").exists()
    assert (GAR / "layers123/started.json").exists()
    assert not subprocess.check_output(["nvidia-smi", "-i", "5,6", "--query-compute-apps=pid",
                                        "--format=csv,noheader"]).strip()
    return job


def trial(rank, job, rendezvous):
    import torch
    import torch.distributed as dist
    import gar_storage118 as storage
    torch.cuda.set_device(rank)
    dist.init_process_group("cuda:nccl", init_method=rendezvous, rank=rank, world_size=2)
    try:
        xs = [float(1 + rank)] * 500
        storage.rotate(job, 500, xs, (50000, 46000, 30000), None)
        assert not xs
    finally:
        dist.destroy_process_group()


def test():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,6"
    import torch.multiprocessing as mp
    import gar_storage_test118 as fixture
    with tempfile.TemporaryDirectory(dir=GAR) as directory:
        job = Path(directory) / fixture.g.RAW
        fixture.save(job, 500)
        mp.spawn(trial, args=(job, (Path(directory) / "nccl").as_uri()), nprocs=2)
        assert read(job / "checkpoint-loss-history.json") == {"500": 1.5}
        assert read(job / "retention118.json")["latest"] == 500
    print("cuda:nccl two-rank mean=1.5, rotation OK", flush=True)


def resume():
    with ExitStack() as ownership:
        for path in (*LOCKS, ROOT / "handoff.lock"):
            lock(ownership.enter_context(path.open("a")))
        job = ready()
        subprocess.run([PY, "-Bu", str(OPS / "gar_resume127.py"), "test"], cwd=B, env=ENV, check=True)
        assert ready() == job
        print(time.ctime(), "resume", complete(10000), flush=True)
        run("gar_train117.py", "run", GAR / "run.log")
        assert (GAR / "finished.json").is_file()
    with (STATE / "cabinet-controller.log").open("ab") as log:
        proc = subprocess.Popen([PY, "-uB", str(OPS / "size_experiment_queue.py")], cwd=B, env=ENV,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    receipt = dict(pid=proc.pid, time=time.time(), checkpoint=str(PREVIOUS))
    for folder in (ATTEMPT, SWITCH, GAR / "speed123", GAR / "speed125", PRIOR, ROOT):
        save(folder / "returned.json", receipt)


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["resume"], ["test"]):
        raise SystemExit("gar_resume127.py resume|test")
    (test if sys.argv[1] == "test" else resume)()
