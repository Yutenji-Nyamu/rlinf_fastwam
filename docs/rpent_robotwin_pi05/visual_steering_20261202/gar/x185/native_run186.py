"""Native X-VLA client for an existing 185 EE worker environment. No scheduler."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from native48 import HERE, PANEL, check_bank, noise_seed, read, require


class Native:
    """The GAR tracer requires 160 rows. Keep the raw X policy's 30-row chunks."""
    def __init__(self, policy, scratch):
        self.policy = policy
        self.obs = scratch / "input.npz"
        self.pred = scratch / "output.npz"
        self.reset()

    def reset(self):
        self.elapsed = 0.
        self.raw, self.network, self.inputs, self.calls = [], [], [], []

    def predict(self, packed):
        r = packed["_collection_request"]
        k = len(self.calls) + 1
        seed = noise_seed(r["task"], r["seed"], k)
        require((r["call"], r["noise_seed"]) == (k, seed), "unexpected policy call")
        start = time.monotonic()
        ee = np.asarray(packed["ee"]).reshape(2, 8)
        np.savez(self.obs, rgb=packed["images"], ee=ee)
        action, seconds = self.policy.predict(self.obs, self.pred, packed["text"], seed)
        with np.load(self.pred, allow_pickle=False) as pred:
            raw = pred["raw"]
        require(action.shape == (30, 16) and raw.shape == (30, 20) and
                np.isfinite(raw).all() and np.isfinite(action).all(), "invalid X output")
        self.elapsed += time.monotonic() - start
        self.raw.append(action)
        self.network.append(raw)
        self.inputs.append(ee.flatten())
        self.calls.append(dict(call=k, noise_seed=seed, seconds=seconds))
        return dict(action=action)


def run(worker, client, entry, t, bank, out, revision):
    """Execute one task. All 48 seeds come from the frozen list, independent of outcomes."""
    name = entry["task"]
    require(worker.tasks[t] == name == bank["task"], "task mismatch")
    require(len(set(r[0] for r in entry["cases"])) == len(entry["cases"]) == 48, name)
    os.environ["SIM_TWIN_TASK"] = name
    route = dict(out="native", revision=revision)
    for seed, *_, first in entry["cases"]:
        require(str(noise_seed(name, seed, 1)) == first, "noise mismatch")
        row = bank["by_seed"][str(seed)]
        folder = out / name / str(seed)
        path = folder / "result.json"
        if not path.exists():
            start = time.monotonic()
            ep = worker.scene(t, seed, row, bank)
            try:
                ep.task.actor_pose = True
                worker.execute(ep, 5, None, ep.task, folder, row, bank, client,
                               time.monotonic() - start, route)
            finally:
                worker.close(ep)
        r = read(path)
        require((r["task"], r["seed"], r["text"], r["scenes"], r["checkpoint"]) ==
                (name, seed, row["text"], entry["bank_sha256"], revision), path)
        require(r["space"] == "ee" and not r["reactive"] and not r["errors"] and
                0 < r["steps"] <= r["limit"] and (r["success"] or r["steps"] == r["limit"])
                and len(r["calls"]) == (r["steps"] + 29) // 30, path)
        yield dict(seed=seed, success=r["success"], stable=r["stable"], steps=r["steps"],
                   by300=r["success"] and r["steps"] <= 300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "weights", "source", "overlay", "python"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--task", type=int, choices=range(5), help="default all tasks serially")
    a = parser.parse_args()
    gpu = read(Path(os.environ["RLINF_OPENDW_GPU_SCOPE_MANIFEST"]))
    require(gpu["physical_gpu"] in (5, 6) and str(gpu["physical_gpu"]) == os.environ["CUDA_VISIBLE_DEVICES"]
            and gpu["marker_path"] == os.environ["LD_PRELOAD"], "GPU scope mismatch")
    sys.path[:0] = list(map(str, [HERE/"evalext", HERE.parent/"five182",
                                  HERE.parent/"baseline183", HERE.parent/"multi181"]))
    import evalworker as worker
    from xrun import Policy
    from size_solver_cache import enable
    from robotwin.envs import vector_env
    enable()
    panel = read(PANEL)
    sha = panel["weights"]["weights"]["model.safetensors"]["sha256"]
    with (a.weights / "model.safetensors").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == sha, "weight mismatch")
    a.root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.root) as tmp:
        policy = Policy(a)
        try:
            client = Native(policy, Path(tmp))
            for t, task in enumerate(panel["tasks"]):
                if a.task is not None and a.task != t:
                    continue
                path = worker.D / "tasks" / task["task"] / "bank.json"
                check_bank(task, path)
                b = read(path)
                require(hashlib.sha256(Path(vector_env.__file__).read_bytes()).hexdigest()
                        == b["runtime_sources"]["vector_env"], "simulator mismatch")
                results = list(run(worker, client, task, t, b, a.root, sha))
                worker.write(a.root/task["task"]/"panel.json", results)
        finally:
            policy.close()


if __name__ == "__main__":
    main()
