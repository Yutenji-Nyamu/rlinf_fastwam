"""GAR saves. Training, evaluation and resume use only native fast-disk paths."""
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from size_tiered_checkpoint import WEIGHTS, archive_one, inventory, lock, read, write_json

RAW = "gar117-raw"
GUIDED = "gar117-guided"
FULL = "size_complete.json"
INFER = "inference-only.json"
POLICY = "size_policy.json"
SHARDS = tuple(f"actor/local_shard_checkpoint/checkpoint_rank_{i}.pt" for i in (0, 1))
EVERY = 10_000


def path(job, step):
    return job / "checkpoints" / f"global_step_{step}"


def check(job, step):
    """Never follow an old source or destination link when retiring files."""
    folder = path(job, step)
    if job.name not in (RAW, GUIDED) or folder.resolve() != folder:
        raise ValueError(folder)
    full = (folder / FULL).is_file()
    receipt = read(folder / (FULL if full else INFER))
    policy = read(folder / POLICY)
    if not receipt or receipt.get("stage") != job.name or receipt.get("step") != step:
        raise ValueError(f"Missing or foreign GAR receipt {folder}")
    if not policy or policy.get("step") != step or policy.get("kind") != "full":
        raise ValueError(f"Unexpected GAR policy {folder}")
    if full:
        inventory(folder)
    elif (folder / WEIGHTS).resolve() != folder / WEIGHTS or not (folder / WEIGHTS).is_file():
        raise ValueError(f"Expected native inference weights in {folder}")
    return full


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(folder):
    w = (folder / WEIGHTS).stat()
    return [w.st_size, w.st_ino, w.st_mtime_ns, digest(folder / POLICY)]


def archive(job, cold):
    """The only code touching the slow volume. Publish proof back to the fast volume."""
    if cold.is_relative_to(job) or job.is_relative_to(cold):
        raise ValueError("Independent archive root required")
    with lock(job / "archive118.lock", blocking=False):
        for step in read(job / "retention118.json")["pending"]:
            source = path(job, step)
            check(job, step)
            stamp = identity(source)
            if read(job / "archive118" / f"{step}.json", {}).get("source") == stamp:
                continue
            # Give archive_one a stable view of just the two immutable files.
            # The worker may meanwhile retire the optimizer shards.
            with tempfile.TemporaryDirectory(prefix="gar-archive-", dir=job) as tmp:
                view = Path(tmp) / source.name
                sizes = {}
                for rel in (WEIGHTS, POLICY):
                    (view / rel).parent.mkdir(parents=True, exist_ok=True)
                    os.link(source / rel, view / rel)
                    sizes[rel] = (view / rel).stat().st_size
                write_json(view / FULL, dict(step=step, stage=job.name, files=sizes))
                dest = archive_one(dict(cold=str(cold), reserve_bytes=32 << 30), view, False)
                hashes = {rel: digest(view / rel) for rel in sizes}
                if hashes != {rel: digest(dest / rel) for rel in sizes} or identity(source) != stamp:
                    raise OSError(f"Archive readback mismatch {source}")
            write_json(job / "archive118" / f"{step}.json",
                       dict(step=step, source=stamp, sha256=hashes, destination=str(dest)))


def kick(job):
    if any(read(job / "archive118" / f"{s}.json", {}).get("source") != identity(path(job, s))
           for s in read(job / "retention118.json")["pending"]):
        # A busy or unavailable archive leaves its source pinned and is retried
        # on the next save. No read from the slow mount on either training rank.
        with (job / "archive118.log").open("ab") as log:
            try:
                subprocess.Popen([sys.executable, "-Bu", str(Path(__file__).resolve()), "archive", str(job)],
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as error:
                log.write((str(error) + "\n").encode())


def inference_only(folder):
    # The existing launcher discovers resume points by the FULL marker alone.
    if (folder / FULL).exists():
        (folder / FULL).replace(folder / INFER)
    for rel in SHARDS:
        if (folder / rel).resolve() != folder / rel:
            raise ValueError(f"Foreign shard {folder / rel}")
        (folder / rel).unlink(missing_ok=True)
    shards = (folder / SHARDS[0]).parent
    if shards.exists():
        shards.rmdir()


def retire(folder):
    # Only remove files written by the GAR checkpoint protocol.
    for rel in (WEIGHTS, POLICY, INFER):
        (folder / rel).unlink()
    (folder / WEIGHTS).parent.rmdir()
    (folder / "actor").rmdir()
    folder.rmdir()


def finish_legacy_rotation(job):
    # The old 117 rotation was interrupted after removing the 9k policy and
    # weights. Only this exact pair of residual shards may bypass inventory.
    folder = path(job, 9000)
    if job.name != RAW or folder.resolve() != folder or (folder / WEIGHTS).exists() or (folder / POLICY).exists():
        return False
    marker = read(folder / FULL, {})
    payload = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    if (marker.get("stage") != RAW or marker.get("step") != 9000 or payload != {FULL, *SHARDS}
            or any(p.is_symlink() for p in folder.rglob("*"))):
        return False
    if not (check(job, 9500) and check(job, 10000)):
        raise ValueError("Legacy retirement requires two new full saves")
    inference_only(folder)
    (folder / INFER).unlink()
    (folder / WEIGHTS).parent.rmdir()
    (folder / "actor").rmdir()
    folder.rmdir()
    return True


def commit(job, step, loss, keep, parent):
    if step <= 0 or step % 500 or not math.isfinite(loss) or not check(job, step):
        raise ValueError((step, loss))
    if bool(parent) != (job.name == GUIDED):
        raise ValueError(f"Unexpected GAR parent for {job.name}")
    policy = path(job, step) / POLICY
    meta = read(policy)
    meta.update(gar_parent=str(parent) if parent else None, gar_guided=bool(parent))
    write_json(policy, meta)
    losses = read(job / "checkpoint-loss-history.json", {})
    losses[str(step)] = loss
    write_json(job / "checkpoint-loss-history.json", losses)

    present = sorted(int(p.name[12:]) for p in (job / "checkpoints").glob("global_step_*")
                     if (p / FULL).is_file() or (p / INFER).is_file())
    if present[-1] != step:
        raise ValueError("Cannot rotate over a newer checkpoint")
    rolling = [s for s in present if (path(job, s) / FULL).is_file()][-2:]
    for s in rolling:
        check(job, s)
    ranked = sorted((s for s in present if str(s) in losses), key=lambda s: (losses[str(s)], s))
    best = ranked[:2]
    selected = list(keep)
    if job.name == GUIDED:
        other = next((s for s in ranked if s not in (50000, 45000)), 30000)
        selected = [50000, other, 45000]
    # If data2 stays unavailable, never accumulate more than one extra hot
    # weight file. A previously scheduled archive always keeps its source.
    # The regular evaluation milestones still queue and remain fast-local.
    pending = []
    skipped = read(job / "retention118.json", {}).get("skipped", [])
    for s in present:
        if s % EVERY == 0 and s not in skipped:
            proof = read(job / "archive118" / f"{s}.json", {})
            if proof.get("source") != identity(path(job, s)):
                if s == step and pending and s not in keep:
                    skipped.append(s)
                else:
                    pending.append(s)
    pinned = set(rolling + best + selected + list(keep) + pending)
    for s in present:
        if s in rolling:
            continue
        if s == 9000 and s not in pinned and finish_legacy_rotation(job):
            continue
        folder = path(job, s)
        check(job, s)
        if read(folder / POLICY).get("gar_guided") != bool(parent):
            raise ValueError(f"Unmanaged checkpoint {folder}")
        inference_only(folder)
        if s not in pinned:
            retire(folder)
    record = dict(latest=step, full=rolling, best=best, evaluation=selected, pending=pending, skipped=skipped,
                  inference=sorted((set(present) & pinned) - set(rolling)))
    write_json(job / "retention118.json", record)
    return record


def rotate(job, step, losses, keep, parent):
    """Called by both ranks after the ordinary SizeWorker save has committed."""
    import torch
    import torch.distributed as dist
    device = "cuda" if dist.get_backend() == "nccl" else "cpu"
    stats = torch.tensor([math.fsum(losses), len(losses)], dtype=torch.float64, device=device)
    dist.all_reduce(stats)
    total, n = stats.tolist()
    if n != 500 * dist.get_world_size():
        raise ValueError(f"Expected one loss per B32 update on each rank, observed {n}")
    error = [None]
    if dist.get_rank() == 0:
        try:
            commit(job, int(step), total / n, keep, parent)
            kick(job)
        except Exception as exc:
            error[0] = repr(exc)
    dist.broadcast_object_list(error, src=0)
    if error[0]:
        raise RuntimeError(f"GAR save rotation failed: {error[0]}")
    losses.clear()


def candidates(job):
    record = read(job / "retention118.json")
    if record["latest"] != 50000:
        raise ValueError("Candidate set is not final")
    for step in record["evaluation"]:
        check(job, step)
    # The final trainer may have exited while its last archive was in flight.
    kick(job)
    return record["evaluation"]


def seal(job, selected):
    record = read(job / "retention118.json")
    if (job.name != RAW or record["latest"] != 50000 or not check(job, 50000) or
            Path(selected) not in [path(job, s) for s in record["evaluation"]]):
        raise ValueError("Expected a completed GAR raw job and its selected parent")
    check(job, int(Path(selected).name[12:]))
    for step in record["full"][:-1]:
        check(job, step)
        inference_only(path(job, step))
        record["inference"] = sorted(set(record["inference"]) | {step})
    record["full"] = [50000]
    write_json(job / "retention118.json", record)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "archive":
        raise SystemExit("gar_storage118.py archive GAR_JOB")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))
    from size_runtime import OUT
    os.nice(12)
    root = Path(sys.argv[2])
    try:
        archive(root, OUT / "gar118" / root.name)
    except BlockingIOError:
        pass
