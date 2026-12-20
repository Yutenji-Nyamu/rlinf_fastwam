"""Compare isolated full GAR episodes on physical 5/6. No queue or scoring changes.

run is for a reserved two-device slot only. All descendants are time bounded.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import size_experiment_queue as q
from gar_eval117 import candidate
from size_runtime import environment, policy_command

ROOT = q.STATE / "cabinet-priority/gar117/probe130e"
RAW = Path("/data/chenyiteng/models/cabinet-clean-192/gar117-raw/checkpoints")
PORT = {5: 63535, 6: 63536}
HOOK = "        cpu_pool=attach(active,3)"
ACCEL = """
        from sim_control110 import install as gripper
        from sim_cpu79 import attach as pair
        for ep in active:
            gripper(ep.task.robot)
            pair(ep.task, "paired", False)"""


def stage(folder, fast_card):
    src = q.B / "inference/size_eval_episode.py"
    original = src.read_text()
    runtime = (q.OPS / "size_runtime.py").read_text()
    marker = 'str(B/"inference/size_eval_episode.py")'
    assert original.count(HOOK) == runtime.count(marker) == 1
    prefix = f"import sys\nsys.path[:0]=[{str(q.OPS)!r}]\n"
    # Keep all paths, imports and the reset protocol tied to the original job.
    changed = prefix + f"__file__={str(src)!r}\n" + original.replace(HOOK, HOOK + ACCEL)
    modified = folder / "candidate130e.py"
    runtime = prefix + runtime.replace(marker, f'({str(modified)!r} if int(card)=={fast_card} else {marker})')
    for path, data in ((modified, changed), (folder / "size_runtime.py", runtime)):
        compile(data, str(path), "exec")
        path.write_text(data)


def signature(case):
    import numpy as np
    result = q.read(case / "result.json")
    chunks = list(map(json.loads, (case / "chunks.jsonl").read_text().splitlines()))
    assert result["calls"] == len(chunks) and result["condition"] == "A"
    digest = hashlib.sha256()
    for name in ("initial.png", "final.png"):
        digest.update((case / name).read_bytes())
    for name in ("scorer.npz", *(f"input-{x['start']:04d}.npz" for x in chunks)):
        with np.load(case / name, allow_pickle=False) as f:
            for k in sorted(f.files):
                x = f[k]
                digest.update(str((name, k, str(x.dtype), x.shape)).encode())
                digest.update(x.tobytes())
    for chunk in chunks:
        del chunk["batch"]
        digest.update(json.dumps(chunk, sort_keys=True).encode())
    return dict(seed=result["seed"], calls=result["calls"], steps=result["steps"],
                won=result["native_success"], sha256=digest.hexdigest())


def gpu(args):
    model = args.checkpoint or max((p.parent for p in RAW.glob("global_step_*/size_complete.json")),
                                  key=lambda p: int(p.name[12:]))
    spec = candidate(model, ROOT, "ae")
    assert q.CARDS == (5,6) and not q.read(model / "size_policy.json")["gar_guided"]
    _, bank = q.cohort("formal", spec["label"])
    seeds = bank["seeds"][:args.n]
    stamp = time.time_ns()
    dst = ROOT / f"ab-{stamp}"
    out = {card: dst / f"p{card}{q.CABINET_PROTOCOL}/formal/A" for card in q.CARDS}
    commands = {}
    for card in q.CARDS:
        env = environment(card)
        assert env["CUDA_VISIBLE_DEVICES"] == str(card)
        assert q.read(Path(env["RLINF_OPENDW_GPU_SCOPE_MANIFEST"]))["physical_gpu"] == card
        cmd = [sys.executable, str(q.OPS / "size_runtime.py"), str(card), "policy",
               "--model-path", str(model), "--rlinf-repo", q.setting("--pi05-rlinf-repo"),
               "--port", str(PORT[card]), "--max-batch", "48",
               "--metrics", str(out[card] / f"batches-g{card}.jsonl")]
        assert policy_command(cmd[4:])[2:5] == [str(q.OPS / "cabinet_policy73.py"), "serve", "normal"]
        commands[card] = cmd
    print("GAR130e", model, seeds, dst, flush=True)
    started = time.monotonic()
    results = []
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=2) as threads:
        services = []
        for card in q.CARDS:
            out[card].mkdir(parents=True)
            services.append(q.start_service(stack, commands[card], PORT[card], out[card] / "policy.log"))
        q.wait_services(services)
        load_s = time.monotonic() - started
        print("services ready", load_s, flush=True)
        for i, fast in enumerate((6,5)[:args.rounds]):
            base = dst / f"pair-{i}"
            base.mkdir()
            stage(base, fast)
            dirs = {c: base / f"g{c}{q.CABINET_PROTOCOL}/formal/A" for c in q.CARDS}
            with patch.object(q, "OPS", base):
                submitted = {}
                for card in q.CARDS:
                    dirs[card].mkdir(parents=True)
                    submitted[card] = threads.submit(q.wave, card, "A", seeds, dirs[card],
                                                     model, PORT[card], 0)
                for card, task in submitted.items():
                    row = task.result()
                    print("wave", i, card, card == fast, row, flush=True)
                    if row["code"] or row["completed"] != seeds:
                        raise RuntimeError(f"Review {dirs[card]}")
                    cases = [dirs[card]/f"seed-{s}" for s in seeds]
                    stats = [q.read(p/"result.json") for p in cases]
                    row.update(fast=card == fast, pair=i, signatures=list(map(signature,cases)),
                               episode_s=[r['seconds'] for r in stats])
                    results.append(row)
                    q.save(dst / "partial.json", results)
        for card in q.CARDS:
            requests = [r for l in (out[card] / f"batches-g{card}.jsonl").read_bytes().splitlines()
                        for r in json.loads(l)["requests"]]
            assert requests and all(r["numerical_width"] == 16 and "prompt_route" not in r for r in requests)
            assert len(requests) == sum(s["calls"] for r in results if r["card"] == card for s in r["signatures"])
    report = dict(step=spec["step"], load_s=load_s, paired=results,
                  equal=all(r["signatures"] == results[0]["signatures"] for r in results))
    q.save(dst / "report.json", report)
    print("GAR130e comparison", json.dumps(report))
    if not report["equal"]:
        raise ValueError("Different inputs, actions, states, or terminal results")


def cpu(folder):
    import sim_cpu79 as sim
    from sim_control110 import install
    original = sim.attach

    def hook(task, mode, profile):
        if mode == "candidate":
            install(task.robot)
        return original(task, "paired" if mode == "candidate" else "native", False)

    assert os.environ.get("SHARE_CPU_IMPORTS") == "1"
    with patch.object(sim, "attach", hook), patch.object(sim, "ThreadPoolExecutor", lambda n: ThreadPoolExecutor(max_workers=1)):
        sim.launch(folder, 16, 8, 0, 700, ["native", "candidate", "candidate", "native"], 0)
    rows = q.read(folder / "report.json")
    assert len({row["digest"] for row in rows}) == 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["run", "cpu", "_child"])
    parser.add_argument("--timeout", type=int, default=540)
    parser.add_argument("--n", type=int, choices=range(1,5), default=1)
    parser.add_argument("--rounds", type=int, choices=(1,2), default=2)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.mode == "cpu":
        cpu(ROOT / f"physics-{time.time_ns()}")
    elif args.mode == "run":
        from gar_guard130e import bounded
        sys.exit(bounded([sys.executable, "-Bu", __file__, "_child", *sys.argv[2:]], args.timeout))
    else:
        with patch.dict(os.environ, CABINET_BATCH_MODE="fixed16"):
            gpu(args)
