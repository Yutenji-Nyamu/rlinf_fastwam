"""One-step GAR. Take over at a committed slot-3 save and return its queue after evaluation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gar_priority117 import B, ENV, OPS, PY, STATE, read, save, status
from gar_guard130e import bounded
from timing137_gate import probe

HERE = Path(__file__).resolve().parent
ROOT = STATE / "cabinet-priority/gar117"
TRAIN = ROOT / "train142/train142.py"
EVAL = ROOT / "eval142/eval142.py"
CAPTURE = ROOT / "recovery142/route142_capture.py"
TASK = "put_object_cabinet"


def candidates(job):
    record = read(job / "retention118.json")
    scores = read(job / "checkpoint-loss-history.json")
    assert record["latest"] == 50000
    s = min((int(k) for k in scores if int(k) not in (45000, 50000)),
            key=lambda k: (float(scores[str(k)]), k))
    steps = [50000, s, 45000]
    assert steps == record["evaluation"]
    paths = [job / "checkpoints" / ("global_step_" + str(i)) for i in steps]
    for path, step in zip(paths, steps):
        policy = read(path / "size_policy.json")
        assert policy["step"] == step and policy["gar_guided"]
        assert (path / "actor/model_state_dict/full_weights.pt").stat().st_size > 0
    return paths


def eval_cmd(paths, action="select"):
    return [PY, "-Bu", str(EVAL), action, "--ops", str(OPS),
            "--output", str(ROOT / "one-selection"), *map(str, paths)]


def stage(name, **kw):
    print(time.ctime(), name, kw, flush=True)
    status("gar142_" + name, task=TASK, cards=[5, 6], **kw)


def collect(seconds):
    cmd = [sys.executable, "-Bu", str(CAPTURE), "--cards", "5,6",
           "--lanes-per-card", "4", "--max-seconds", "360"]
    return bounded(cmd, 540)


def execute(job, step, latest, capture):
    dest = job.parent / "gar142-one"
    env = dict(ENV, PYTHONPATH=os.pathsep.join(map(str, [TRAIN.parent, B/"training", B/"rlinf", OPS])),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    assert ENV["CUDA_VISIBLE_DEVICES"] == "5,6"

    def eligible():
        v = read(STATE / "queue.json")
        return v["pid"] == os.getpid() and v["stage"].startswith("gar142_") and latest(job) == step

    def short(name, launch):
        stage(name, resume=step)
        t = time.time()
        result = probe(eligible, launch)
        save(HERE / (name + ".json"), dict(result, seconds_elapsed=time.time()-t))
        print(time.ctime(), name, result, flush=True)
        return result.get("code") == 0

    def train(mode):
        return subprocess.call([PY, "-Bu", str(TRAIN), mode], env=env, cwd=B)

    # Additional cases are for the next dataset only. No dependence on the outcome of this capture.
    if capture and not short("capture", collect):
        print("Capture incomplete. Keep all verified images and continue with frozen 89.", flush=True)
    if not short("probe", lambda _: train("probe")) or not (TRAIN.parent/"passed142.json").is_file():
        raise RuntimeError("No accepted two-card update")
    assert eligible()
    stage("training", phase="one", directory=str(dest), target=50000, resume=step)
    if train("run") != 0:
        raise RuntimeError("See training launch log")
    paths = candidates(dest)
    stage("evaluation", phase="one", candidates=[int(p.name[12:]) for p in paths],
          budgets=list(range(5)), resume=step)
    assert (ROOT/"native141/accepted.json").is_file()
    subprocess.run(eval_cmd(paths), cwd=B, env=ENV, check=True)
    out = ROOT / "one-selection"
    summary = read(out / "matrix.json")
    assert summary["total_episodes"] == 2880
    save(HERE/"done.json", dict(time=time.time(), episodes=2880, selected=read(out/"selected.json")))


def controller(mode, step, identity, capture):
    assert __debug__ and step % 500 == 0 and 0 < step < 30000
    assert HERE.parent == ROOT and HERE.name.startswith("queue142")
    assert TRAIN.is_file() and EVAL.is_file() and (not capture or CAPTURE.is_file())
    src = (HERE/"scene138.py").read_text()
    for old,new in [('/scene138"', '/'+HERE.name+'"'), ('"grasp"', '"open"'),
                    ('slot3-grasp-', 'slot3-open-'), ('TARGET = 28000', f'TARGET = {step}'),
                    ('TEST = OPS / "gar_scene135.py"', 'TEST = WORK / "queue142.py"')]:
        assert src.count(old) == 1
        src = src.replace(old,new)
    ctx = dict(__name__="handoff142", __file__=__file__)
    exec(compile(src, "scene138.py", "exec"), ctx)
    ctx["compare"] = lambda job: execute(job, step, ctx["latest"], capture)
    ctx["main"](mode, identity)


if __name__ == "__main__":
    controller(sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3]), "--capture" in sys.argv[4:])
