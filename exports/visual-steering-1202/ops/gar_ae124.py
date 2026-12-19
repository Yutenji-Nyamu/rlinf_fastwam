"""CPU-only GAR checkpoint experiment. Pass global_step_N (or actor), a NEW
directory, and optionally --base path/to/model.safetensors. Sources stay read-only.

load_model(folder, base) returns the original inference state dict. load_rank
reuses this dict's tensors for either native RLinf resume state. If frozen.pt
was needed, the folder is self-contained and base is ignored on restore.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


# SizeWorker.model_provider_func plus the extra guided-stage projection.
EXPERT = ("paligemma_with_expert.gemma_expert.", "action_in_proj.",
          "action_out_proj.", "time_mlp_in.", "time_mlp_out.", "gar_mask_proj.")


def load(path):
    # Same allowlist as gar_audit123 for np.random.get_state().
    core = np.core if np.__version__.startswith("1.") else np._core
    safe = [core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype("uint32"))]
    with torch.serialization.safe_globals(safe):
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def raw(tensor):
    # Byte equality distinguishes signed zero and preserves NaN payloads.
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def identical(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and torch.equal(raw(x), raw(y))


def compare(x, y, path):
    ok = type(x) is type(y)
    if ok and torch.is_tensor(x):
        ok = identical(x, y)
    elif ok and isinstance(x, dict):
        ok = list(x) == list(y)
        if ok:
            for key in x:
                compare(x[key], y[key], f"{path}.{key}")
            if hasattr(x, "_metadata") or hasattr(y, "_metadata"):
                compare(getattr(x, "_metadata", None), getattr(y, "_metadata", None), path + "._metadata")
    elif ok and isinstance(x, (tuple, list)):
        ok = len(x) == len(y)
        if ok:
            for i, (left, right) in enumerate(zip(x, y)):
                compare(left, right, f"{path}[{i}]")
    elif ok and isinstance(x, (np.ndarray, np.generic)):
        ok = x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
    elif ok:
        ok = x == y
    if not ok:
        raise ValueError(f"Round-trip mismatch at {path}")


def fingerprint(weights):
    sha = hashlib.sha256()
    for key in sorted(weights):
        t = weights[key]
        sha.update(json.dumps([key, str(t.dtype), list(t.shape)]).encode() + b"\n")
        sha.update(memoryview(raw(t).numpy()))
    return sha.hexdigest()


def originals(base, wanted):
    from safetensors import safe_open

    files = [base] if base.is_file() else sorted(base.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No base safetensors at {base}")
    out = {}
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key in wanted:
                    out[key] = reader.get_tensor(key)
    return out


def base_check(base, frozen):
    src = originals(base, frozen)
    counts = Counter()
    examples = {}
    for key, t in frozen.items():
        s = src.get(key)
        if s is None:
            reason = "missing"
        elif s.shape != t.shape:
            reason = "shape_mismatch"
        elif identical(s, t):
            reason = "bitwise"
        elif s.dtype != t.dtype and identical(s.to(t.dtype), t):
            reason = "cast_only"
        elif s.is_floating_point() and identical(s.bfloat16().to(t.dtype), t):
            reason = "bf16_round"
        else:
            reason = "other"
        counts[reason] += 1
        if len(examples.setdefault(reason, [])) < 3:
            examples[reason].append(key)
    return dict(bitwise=counts["bitwise"] == len(frozen), counts=dict(counts), examples=examples)


def load_model(folder, base=None):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_bytes())
    model = load(folder / "ae.pt")
    keys = meta["keys"]
    expected = {k for k in keys if not k.startswith(EXPERT)}
    if set(model) != set(keys) - expected:
        raise ValueError("Wrong expert keys")
    if meta["frozen"] == "frozen.pt":
        frozen = load(folder / "frozen.pt")
    elif base is not None:
        frozen = originals(Path(base), expected)
    else:
        raise ValueError("Pass the original Sidney safetensors as base")
    if set(frozen) != expected or fingerprint(frozen) != meta["frozen_sha256"]:
        raise ValueError("Frozen tensors do not match this expert")
    # Preserve mapping type, native traversal order and state_dict._metadata.
    both = {**model, **frozen}
    model.clear()
    model.update((k, both[k]) for k in keys)
    return model


def load_rank(folder, rank, model):
    state = load(Path(folder) / f"rank{rank}.pt")
    state["model"].update(model)
    return state


def run(checkpoint, folder, base=None):
    actor = checkpoint if checkpoint.name == "actor" else checkpoint / "actor"
    if base is None:
        base = Path(json.loads((actor.parent / "size_policy.json").read_bytes())["base_model"])
    source = actor / "model_state_dict/full_weights.pt"
    paths = [actor / f"local_shard_checkpoint/checkpoint_rank_{i}.pt" for i in (0, 1)]
    full = load(source)
    guided = "gar_mask_proj.weight" in full
    if len(full) != 813 + int(guided) or not all(torch.is_tensor(t) for t in full.values()):
        raise ValueError(f"Unexpected GAR model with {len(full)} keys")
    ae = copy(full)
    frozen = {k: ae.pop(k) for k in full if not k.startswith(EXPERT)}
    groups = {p: sum(t.numel() for k, t in ae.items() if k.startswith(p)) for p in EXPERT}
    if not all(groups[p] for p in EXPERT[:-1]) or not frozen:
        raise ValueError(f"Unexpected expert groups: {groups}")
    ranks = [load(p) for p in paths]
    small = []
    for state in ranks:
        if set(state["model"]) != set(full) or not {"optimizers", "lr_schedulers", "rng", "fsdp_version"} <= state.keys():
            raise ValueError("Unexpected RLinf resume state")
        reduced = copy(state)
        reduced["model"] = copy(state["model"])
        reduced["model"].clear()  # Keep only the native container and metadata.
        small.append(reduced)

    # Match the benchmark's rank-parallel writes, then the inference save.
    # All validation, cold preparation and hashing are timed separately.
    folder.mkdir(exist_ok=False)
    out = [folder / f"rank{i}.pt" for i in (0, 1)]
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(torch.save, small, out))
    split = perf_counter()
    torch.save(ae, folder / "ae.pt")
    end = perf_counter()
    report = dict(step_dir=actor.parent.name, keys=len(full), expert_keys=len(ae), frozen_keys=len(frozen),
                  expert_parameters=sum(groups.values()), groups=groups, guided=guided,
                  original_bytes=sum(p.stat().st_size for p in [source, *paths]),
                  ranks_s=split-start, ae_s=end-split, elapsed_s=end-start)
    print("write", json.dumps(report), flush=True)

    check = base_check(base, frozen)
    report["base_check_s"] = perf_counter() - end
    report["base"] = check
    print("base", json.dumps(check), flush=True)
    start = perf_counter()
    digest = fingerprint(frozen)
    report["hash_s"] = perf_counter() - start
    report["frozen_sha256"] = digest
    report["once_s"] = 0
    if not check["bitwise"]:
        start = perf_counter()
        torch.save(frozen, folder / "frozen.pt")
        report["once_s"] = perf_counter() - start
    meta = dict(keys=list(full), frozen="base" if check["bitwise"] else "frozen.pt", frozen_sha256=digest)
    (folder / "manifest.json").write_text(json.dumps(meta))
    sizes = {p.name: p.stat().st_size for p in folder.iterdir()}
    report.update(file_bytes=sizes, once_bytes=sizes.get("frozen.pt", 0),
                  files_bytes=sum(sizes.values()) - sizes.get("frozen.pt", 0))

    start = perf_counter()
    recovered = load_model(folder, base)
    compare(full, recovered, "full")
    report["full_bitwise_keys"] = len(full)
    report["rank_checks"] = []
    for i, original in enumerate(ranks):
        restored = load_rank(folder, i, recovered)
        compare(original, restored, f"rank{i}")
        report["rank_checks"].append(dict(rank=i, bitwise_keys=len(restored["model"]),
                                          identical_fields=sorted(restored.keys() - {"model"})))
        del restored
    report.update(cpu_restored_equal=True, verify_s=perf_counter() - start)
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("new_dir", type=Path)
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.checkpoint, args.new_dir, args.base), indent=2), flush=True)
