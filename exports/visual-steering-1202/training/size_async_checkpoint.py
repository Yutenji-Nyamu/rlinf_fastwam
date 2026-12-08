"""Stage the native two-rank checkpoint in host RAM; publish its unchanged files on Data2."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import torch.distributed as dist


def write_json(path, value):
    temp = path.with_name("." + path.name + ".tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish(staging, folder, step, job, started, pause):
    """Only the background writer accesses staging after both ranks finish capture."""
    started_write = time.monotonic()
    actor = staging / "actor"
    full = actor / "model_state_dict/full_weights.pt"
    shards = list((actor / "local_shard_checkpoint").glob("checkpoint_rank_*.pt"))
    if not full.is_file() or len(shards) != 2:
        raise ValueError("Missing native inference weights or a training shard in RAM")
    files = [entry for entry in staging.rglob("*") if entry.is_file()]
    nbytes = 0
    folders = set()
    for source in files:
        target = folder / source.relative_to(staging)
        target.parent.mkdir(exist_ok=True, parents=True)
        partial = target.with_name("." + target.name + ".writing")
        shutil.copyfile(source, partial)
        size = source.stat().st_size
        if partial.stat().st_size != size:
            raise IOError(f"Incomplete checkpoint copy of {source.name}")
        with partial.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(partial, target)
        folders.update((target.parent, *[a for a in target.parent.parents if a.is_relative_to(folder)]))
        nbytes += size
    for parent in sorted(folders, key=lambda path:len(path.parts), reverse=True):
        sync_directory(parent)
    receipt = dict(step=step, stage=job, storage="host_ram_then_data2",
                   capture_seconds=pause, background_write_seconds=time.monotonic()-started_write,
                   save_seconds=time.monotonic()-started, bytes=nbytes, files=len(files))
    write_json(folder / "size_complete.json", receipt)
    sync_directory(folder)
    shutil.rmtree(staging)
    return receipt


class HostCheckpointWriter:
    def __init__(self, worker):
        self.rank = worker._rank
        self.world = worker._world_size
        cfg = worker.cfg
        decision = Path(cfg.runner.logger.log_path).parent / "checks/action-expert-host-checkpoint.json"
        self.enabled = (bool(cfg.actor.get("size_checkpoint_trial")) or
                        (decision.is_file() and json.loads(decision.read_bytes())["applied"]))
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="size-checkpoint") if self.rank == 0 else None
        self.pending = None

    def wait(self):
        error = [None]
        if self.rank == 0 and self.pending is not None:
            try:
                self.pending.result()
            except Exception as exc:
                error[0] = f"{type(exc).__name__}: {exc}"
            finally:
                self.pending = None
        dist.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(f"Background checkpoint publication failed: {error[0]}")

    def allocate(self, folder, previous):
        # Existing complete native files give the real footprint for this exact job.
        stage = [None]
        if self.rank == 0 and self.world == 2 and previous is not None:
            try:
                previous_actor = previous / "actor"
                sizes = [f.stat().st_size for f in previous_actor.rglob("*") if f.is_file()]
                available = shutil.disk_usage("/dev/shm").free
                if sizes and available > sum(sizes)*1.05:
                    stage[0] = tempfile.mkdtemp(prefix=f"size-sft-{os.getuid()}-{folder.name}-",dir="/dev/shm")
            except OSError:
                # The normal native saver can still publish directly to the output filesystem.
                stage[0] = None
        dist.broadcast_object_list(stage, src=0)
        return Path(stage[0]) if stage[0] else None

    def save(self, save_path, step, cfg, native_save, policy):
        if not self.enabled:
            return False
        self.wait()
        folder = Path(save_path).parent
        previous = Path(cfg.runner.resume_dir) if cfg.runner.resume_dir else None
        if previous is None or not previous.is_dir():
            completed = folder.parent.glob("global_step_*/size_complete.json")
            previous = max((m.parent for m in completed), key=lambda p:int(p.name[12:]), default=None)
        started = time.monotonic()
        stage = self.allocate(folder, previous)
        if stage is None:
            return False
        actor = stage / "actor"
        actor.mkdir(exist_ok=True)
        native_save(str(actor), step)
        if self.rank == 0:
            (stage / "size_policy.json").write_text(json.dumps(policy))
        dist.barrier()
        elapsed = time.monotonic()-started
        if self.rank == 0:
            self.pending = self.pool.submit(publish, stage, folder, step, cfg.runner.logger.experiment_name,
                                            started, elapsed)
        if step >= cfg.runner.max_steps or folder.name == "best_model":
            self.wait()
        return True
