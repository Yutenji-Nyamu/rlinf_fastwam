"""One isolated reset comparison between training and the first guided score.

No policy, score, saved answers, renderer patches or physics substitutions.
Eight simulation processes keep their native scenes resident as in a real wave.
"""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

# Warmup, then A/B and B/A on identical seeds per lane. Half of each GPU goes first.
ORDER = [(8, 0), (8, 8), (4, 8), (4, 16), (8, 16)]


def write(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def worker(root, i, dry):
    if not dry:
        import resource
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import patch
        from size_eval_episode import Episode, Pi05VLAClient
        from size_solver_cache import enable_if_verified
        from robotwin.envs import vector_env
        from size_runtime import B
        from gar_memory135 import live
        scope = json.loads(Path(os.environ["RLINF_OPENDW_GPU_SCOPE_MANIFEST"]).read_bytes())
        card = 5 + i % 2
        assert str(card) == os.environ["CUDA_VISIBLE_DEVICES"] == str(scope["physical_gpu"])
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft < 8192:
            resource.setrlimit(resource.RLIMIT_NOFILE, (8192 if hard == -1 else min(8192, hard), hard))
        state = B / "size-ranking-1207"
        enable_if_verified(state / "solver-cache-verified.json")
        args = SimpleNamespace(condition="A", checkpoint=str(root/"empty"), policy_endpoint="http://127.0.0.1:1",
                               instruction_manifest=B/"public/cabinet-train-origin192-v1.json",
                               screened_reset=(state/"cabinet-screened-reset-verified.json").is_file())
        seeds = json.loads(args.instruction_manifest.read_bytes())["seeds"]
        factory = vector_env.class_decorator
        held = []

        def instrument(*a, **kw):
            task = factory(*a, **kw)
            native = task.get_obs

            def observe(*x, **y):
                start = time.monotonic()
                result = native(*x, **y)
                obs.append(time.monotonic()-start)
                return result
            task.get_obs = observe
            return task

    print("ready", flush=True)
    for j, (_, offset) in enumerate(ORDER):
        assert sys.stdin.readline().strip() == str(j)
        if dry:
            time.sleep(.01)
            result = dict(seed=i+offset, digest=str(i+offset), setup_s=.01, obs_s=[])
        else:
            if live(card, "free", 8000) < 8000:
                raise RuntimeError("Insufficient free memory")
            seed = seeds[offset+i]
            args.output = root / f"phase-{j}"
            obs = []
            with patch.object(Pi05VLAClient, "validate_contract", lambda self: None), \
                    patch.object(vector_env, "class_decorator", instrument):
                t = time.monotonic()
                ep = Episode(args, seed)
                held.append(ep)
                setup = time.monotonic()-t
            first_times = list(obs)
            view, _ = ep.observe()
            h = hashlib.sha256()
            for a in [view["views"][k]["rgb"] for k in ("head", "left_wrist", "right_wrist")] + [
                    view["robot_state"]["qpos_target14"], np.array(json.loads((ep.out/"initial.json").read_bytes())["xyz"])]:
                a = np.asarray(a)
                h.update(str((a.shape, a.dtype)).encode())
                h.update(a.tobytes())
            result = dict(seed=seed, digest=h.hexdigest(), setup_s=setup, obs_s=first_times,
                          second_obs_s=obs[len(first_times):])
        write(root / f"lane-{i}-{j}.json", result)
        print("done", j, flush=True)
    assert sys.stdin.readline().strip() == "release"
    if not dry:
        for ep in held:
            ep.env.offload(clear_cache=True)


def suite(root, dry):
    from size_runtime import environment, AP, B
    from size_experiment_queue import stop_process
    start = time.monotonic()
    rows = []
    with ExitStack() as stack:
        children = []
        for i in range(8):
            env = None if dry else environment(5+i%2)
            log = stack.enter_context((root / f"lane-{i}.log").open("w"))
            p = subprocess.Popen([sys.executable if dry else AP, "-Bu", __file__, "mock" if dry else "worker",
                                  str(root), str(i)], stdin=subprocess.PIPE, stdout=log, stderr=log,
                                 text=True, cwd=B/"rpent", env=env)
            stack.callback(stop_process, p)
            children.append(p)

        def wait(ids, phase):
            while True:
                if all((root / f"lane-{i}-{phase}.json").is_file() for i in ids):
                    return
                if any(children[i].poll() is not None and not (root / f"lane-{i}-{phase}.json").exists() for i in ids):
                    raise RuntimeError("Missing scene record")
                time.sleep(.025)

        for j, (width, offset) in enumerate(ORDER):
            t = time.monotonic()
            for k in range(0, 8, width):
                ids = range(k, k+width)
                for i in ids:
                    children[i].stdin.write(str(j)+"\n")
                    children[i].stdin.flush()
                wait(ids, j)
            seconds = time.monotonic()-t
            samples = [json.loads((root/f"lane-{i}-{j}.json").read_bytes()) for i in range(8)]
            rows.append(dict(phase=j, concurrency=width, wall_s=seconds, samples=samples))
            write(root/"progress.json", rows)
        for p in children:
            p.stdin.write("release\n")
            p.stdin.flush()
        status = [p.wait() for p in children]
    matches = [sum((x["digest"], x["seed"]) == (y["digest"], y["seed"])
                   for x,y in zip(rows[a]["samples"], rows[b]["samples"])) for a,b in ((1,2),(3,4))]
    write(root/"result.json", dict(simulated=dry, elapsed_s=time.monotonic()-start, exit_codes=status,
                                 matches=matches, phases=rows))
    if any(status) or matches != [8,8]:
        raise RuntimeError("Review lane logs or image differences")


def preflight(output):
    """Consume one explicit request. Never change the production evaluator on a probe result."""
    from gar_guard130e import bounded
    from size_experiment_queue import STATE, CARDS, read
    base = STATE / "cabinet-priority/gar117"
    root = base / "probe135"
    ticket = root / "requested.json"
    if not ticket.is_file() or output.resolve() != base/"guided-selection" or (output/"candidates.json").exists():
        return
    job = read(STATE/"queue.json")
    if (job.get("stage"), job.get("phase"), job.get("cards"), CARDS) != ("gar_evaluation", "guided", [5,6], (5,6)):
        return
    assert read(ticket) == dict(cards=[5,6], seconds=390, scenes=40)
    folder = root/"real"
    folder.mkdir()
    ticket.rename(root/"started.json")
    free = subprocess.check_output(["nvidia-smi","-i","5,6","--query-gpu=memory.free",
                                    "--format=csv,noheader,nounits"], text=True, timeout=12)
    if len(free.splitlines()) != 2 or min(map(int,free.splitlines())) < 60000:
        write(folder/"exit.json", dict(skipped="devices still occupied"))
        return
    rc = bounded([sys.executable, "-Bu", __file__, "run", str(folder)], 390)
    write(folder/"exit.json", dict(code=rc, at=time.time()))


if __name__ == "__main__":
    mode, path = sys.argv[1:3]
    if mode in ("mock", "worker"):
        worker(Path(path), int(sys.argv[3]), mode=="mock")
    elif mode in ("dry", "run"):
        suite(Path(path), mode=="dry")
    else:
        raise SystemExit(2)
