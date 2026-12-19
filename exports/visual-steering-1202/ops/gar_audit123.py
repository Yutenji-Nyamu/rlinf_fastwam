"""Read-only CPU check of a GAR two-rank checkpoint, including every model value."""
import argparse
from collections import Counter
from collections.abc import Mapping
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


def load(path):
    # RLinf includes np.random.get_state() in the local resume files.
    core = np.core if np.__version__.startswith("1.") else np._core
    safe = [core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype("uint32"))]
    with torch.serialization.safe_globals(safe):
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def storage_sizes(tree):
    sizes = {}

    def visit(x):
        if torch.is_tensor(x):
            storage = x.untyped_storage()
            sizes[storage.data_ptr()] = storage.nbytes()
        elif isinstance(x, Mapping):
            for y in x.values():
                visit(y)
        elif isinstance(x, (tuple, list)):
            for y in x:
                visit(y)

    visit(tree)
    return sizes


def model_summary(model):
    if not isinstance(model, Mapping) or not model or not all(map(torch.is_tensor, model.values())):
        raise ValueError("Expected a flat nonempty model state dict of tensors")
    sizes = storage_sizes(model)
    return dict(keys=len(model), dtype_counts=dict(Counter(str(t.dtype) for t in model.values())),
                tensor_bytes=sum(t.numel() * t.element_size() for t in model.values()),
                storages=len(sizes), storage_bytes=sum(sizes.values()))


def compare(ref, model):
    errors = Counter()
    examples = []
    equal = 0
    for key in sorted(set(ref) | set(model)):
        if key not in ref or key not in model:
            reason = "extra" if key in model else "missing"
        else:
            a, b = ref[key], model[key]
            if a.shape != b.shape:
                reason = "shape"
            elif a.dtype != b.dtype:
                reason = "dtype"
            elif not torch.equal(a, b):
                reason = "value"
            else:
                equal += 1
                if a.stride() == b.stride() and a.storage_offset() == b.storage_offset():
                    continue
                reason = "layout"
        errors[reason] += 1
        if len(examples) < 4:
            examples.append([key, reason])
    return dict(equal_keys=equal, differences=dict(errors), examples=examples)


def audit(root):
    actor = root if root.name == "actor" else root / "actor"
    full = actor / "model_state_dict/full_weights.pt"
    ranks = [actor / f"local_shard_checkpoint/checkpoint_rank_{i}.pt" for i in range(2)]
    files = {p: p.stat().st_size for p in [full, *ranks]}
    ref = load(full)
    result = dict(step_dir=actor.parent.name, full=dict(file_bytes=files[full], **model_summary(ref)),
                  ranks=[], total_bytes=sum(files.values()))
    saved = 0
    for rank, path in enumerate(ranks):
        state = load(path)
        key = next((k for k in ("model", "model_state_dict") if k in state), None)
        if key is None:
            raise KeyError(f"{path.name} has no model entry, keys={list(state)[:10]}")
        model = state[key]
        rest = {k: v for k, v in state.items() if k != key}
        info = model_summary(model)
        sizes, other = storage_sizes(model), storage_sizes(rest)
        exclusive = sum(sizes[k] for k in sizes.keys() - other.keys())
        check = compare(ref, model)
        result["ranks"].append(dict(rank=rank, file_bytes=files[path], model_field=key,
                                   other_fields=sorted(rest), other_storage_bytes=sum(other.values()),
                                   exclusive_model_bytes=exclusive, **info, **check))
        if not check["differences"]:
            saved += exclusive
        del state, model, rest
    result["matching_models"] = all(not r["differences"] for r in result["ranks"])
    if result["matching_models"]:
        result.update(estimated_redundant_bytes=saved,
                      estimated_single_model_gib=round((result["total_bytes"] - saved) / 2**30, 3),
                      estimated_reduction_pct=round(100 * saved / result["total_bytes"], 2),
                      candidate="Keep full_weights once plus every rank's non-model state. Test restart and next update.")
    else:
        result["candidate"] = "Keep native saves. Inspect mismatches before considering shared weights."
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="global_step_N directory or its actor subdirectory")
    args = parser.parse_args()
    try:
        torch.set_num_threads(1)
        started = time.monotonic()
        report = audit(args.checkpoint)
        report["seconds"] = round(time.monotonic() - started, 3)
        print(json.dumps(report, indent=2))
    except Exception as exc:
        detail = str(exc)
        start = max(0, detail.find("WeightsUnpickler error:"))
        print(f"{type(exc).__name__}: {detail[start:start+400]}", file=sys.stderr)
        sys.exit(1)
