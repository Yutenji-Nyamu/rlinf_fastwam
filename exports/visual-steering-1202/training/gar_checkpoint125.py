"""Two-rank Sidney GAR snapshots. Existing rotation, archive and file names stay intact."""
from copy import copy
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist

from size_tiered_checkpoint import WEIGHTS, inventory, read, sync_dir, write_json

# Reuse the verified Sidney conversion and byte-level comparison from the 9.5k audit.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))
try:
    from gar_ae124 import EXPERT, fingerprint, identical, load, originals
    from gar_compact124 import EMBED, HEAD
finally:
    sys.path.pop(0)

FORMAT = "gar-ae-125"
SHARD = "actor/local_shard_checkpoint/checkpoint_rank_{}.pt"
MARKER = "gar_mask_proj.weight"


def _frozen(base, keys):
    source = originals(Path(base), keys)
    if source.keys() != keys or not {EMBED, HEAD} <= keys:
        raise ValueError("Incomplete Sidney base")
    source[EMBED] = source[HEAD]
    for key in keys:
        yield key, source[key].bfloat16().float()


def _scope(keys, expert, guided):
    frozen = {k for k in keys if not k.startswith(EXPERT)}
    if (len(frozen) != 604 or len(keys) != 813 + guided or len(set(keys)) != len(keys)
            or set(keys) - frozen != expert.keys() or (MARKER in expert) != guided
            or sum(x.numel() for x in expert.values()) != 693422112 + 14336 * guided):
        raise ValueError("Expected an unsharded Sidney action expert and the configured GAR projection")
    return frozen


def pack(model, policy, verified=None):
    """On the first save of each worker, check the actual frozen tensors before omitting them."""
    expert = copy(model)
    for key in model:
        if not key.startswith(EXPERT):
            del expert[key]
    keys = list(model)
    frozen = _scope(keys, expert, policy["gar_guided"])
    if verified is None:
        for key, tensor in _frozen(policy["base_model"], frozen):
            if not identical(tensor, model[key]):
                raise ValueError(f"Cannot reproduce frozen parameter from Sidney: {key}")
        verified = fingerprint({k: model[k] for k in frozen})
    return dict(gar_format=FORMAT, step=policy["step"], keys=keys, expert=expert,
                frozen_sha256=verified)


def expand_weights(payload, path):
    policy = read(Path(path).parents[2] / "size_policy.json")
    if (policy["gar_format"] != FORMAT or payload["gar_format"] != FORMAT
            or payload["step"] != policy["step"]):
        raise ValueError("Mismatched GAR policy and weights")
    expert, keys = payload["expert"], payload["keys"]
    frozen = _scope(keys, expert, policy["gar_guided"])
    base = dict(_frozen(policy["base_model"], frozen))
    if fingerprint(base) != payload["frozen_sha256"]:
        raise ValueError("Sidney base does not reproduce the saved frozen parameters")
    base.update(expert)
    result = copy(expert)
    result.clear()
    result.update((k, base[k]) for k in keys)
    return result


def load_weights(path):
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return expand_weights(payload, path) if "gar_format" in payload else payload


def load_rank(folder, rank, model):
    policy = read(folder / "size_policy.json")
    shard = load(folder / SHARD.format(rank))
    if (shard["gar_format"], shard["rank"], shard["step"]) != (FORMAT, rank, policy["step"]):
        raise ValueError("Mismatched GAR training shard")
    state = shard["state"]
    state["model"].update(model)
    return state


def _checkpoint(worker):
    from rlinf.hybrid_engines.fsdp.strategy.checkpoint import Checkpoint
    from torch.distributed.checkpoint.state_dict import StateDictOptions

    if (worker._world_size != 2 or worker.cfg.actor.fsdp_config.checkpoint_format != "local_shard"
            or worker.is_weight_offloaded or worker.is_optimizer_offloaded):
        raise ValueError("GAR requires the two-rank local_shard training configuration")
    return Checkpoint(worker.model, worker.optimizer, worker.lr_scheduler,
                      StateDictOptions(full_state_dict=False, cpu_offload=True),
                      fsdp_version=worker._strategy.get_fsdp_version(), checkpoint_format="local_shard")


def resume(worker, load_path):
    folder = Path(load_path).parent
    policy = read(folder / "size_policy.json", {})
    if "gar_format" not in policy:
        return False
    if (policy["gar_format"] != FORMAT or policy["gar_guided"] != bool(worker.cfg.actor.gar_parent)
            or read(folder / "size_complete.json", {}).get("step") != policy["step"]):
        raise ValueError("Expected a complete GAR snapshot from the same stage")
    state = load_rank(folder, worker._rank, load_weights(folder / WEIGHTS))
    _checkpoint(worker).load_state_dict(state)  # Native FSDP version, optimizer, scheduler and RNG.
    return True


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    torch.save(value, tmp)
    with tmp.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    sync_dir(path.parent)


def write_rank(folder, rank, state, policy, verified=None):
    if (folder / "size_complete.json").exists() or (folder / "inference-only.json").exists():
        raise FileExistsError(folder)
    if not {"optimizers", "lr_schedulers", "rng", "fsdp_version"} <= state.keys():
        raise ValueError("Incomplete local_shard state")
    state = copy(state)
    model = state["model"]
    state["model"] = copy(model)
    state["model"].clear()
    _write(folder / SHARD.format(rank), dict(gar_format=FORMAT, rank=rank, step=policy["step"], state=state))
    if rank == 0:
        payload = pack(model, policy, verified)
        _write(folder / WEIGHTS, payload)
        return payload["frozen_sha256"]


def publish(folder, policy, stage, started):
    write_json(folder / "size_policy.json", policy)
    files = inventory(folder)
    sync_dir(folder / "actor")
    write_json(folder / "size_complete.json", dict(
        step=policy["step"], stage=stage, storage=FORMAT, bytes=sum(files.values()),
        save_seconds=time.monotonic() - started))
    sync_dir(folder.parent)


def save(worker, save_path, step):
    from rlinf.utils.utils import clear_memory

    started = time.monotonic()
    folder = Path(save_path).parent
    actor = worker.cfg.actor
    policy = dict(kind="full", gar_format=FORMAT, step=step, update_scope="action_expert",
                  base_model=str(actor.size_original_model), trained_from=str(actor.model.model_path),
                  gar_parent=actor.gar_parent, gar_guided=bool(actor.gar_parent))
    clear_memory()
    dist.barrier()
    ready = time.monotonic()
    # local_shard already supplies the complete CPU model on each rank. Collect it just once.
    state = _checkpoint(worker).state_dict()
    collected = time.monotonic()
    failures = [None, None]
    error = None
    try:
        worker._gar_frozen125 = write_rank(folder, worker._rank, state, policy,
                                           getattr(worker, "_gar_frozen125", None))
    except Exception as exc:
        error = repr(exc)
    written = time.monotonic()
    del state
    dist.all_gather_object(failures, error)
    agreed = time.monotonic()
    if any(failures):
        raise RuntimeError(f"GAR checkpoint write failed: {failures}")
    if worker._rank == 0:
        try:
            publish(folder, policy, worker.cfg.runner.logger.experiment_name, started)
        except Exception as exc:
            failures[0] = repr(exc)
    dist.broadcast_object_list(failures, src=0)
    if failures[0]:
        raise RuntimeError(f"GAR checkpoint publication failed: {failures[0]}")
    print("gar_checkpoint_timing", dict(
        step=step, rank=worker._rank, prepare=ready-started, fsdp=collected-ready,
        pack_write=written-collected, release_sync=agreed-written, publish_sync=time.monotonic()-agreed
    ), flush=True)
