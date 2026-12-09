"""Native checkpoints on Data, retained archives on Data2; no model dependency.

The native checkpoint layout and legacy checkpoints/global_step_N entry remain
unchanged. Only directories with our committed ownership marker may be retired.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid

VERSION = "size-tiered-v1"
WEIGHTS = "actor/model_state_dict/full_weights.pt"
CONFIG = "tiered-storage.json"


def sync_dir(path):
    if os.name == "nt":
        return  # Fixtures only; production durability uses Linux directory fsync.
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    sync_dir(path.parent)


@contextmanager
def lock(path, blocking=True):
    """Independent archiver lock and short metadata lock; kernel releases on exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            if stream.read(1) == b"":
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def mode_for_save(settings, step):
    """Resolve the current job's decision once, on rank zero at a save boundary."""
    decision = read(Path(settings["decision"]), {}) if settings.get("decision") else settings
    if not decision.get("enabled", True):
        return None
    mode = decision.get("mode")
    if mode == "enabled":
        return mode
    if mode == "trial" and step % settings.get("trial_step_multiple", 1000) == 0:
        if not read(Path(settings["report"]), {}).get("saved"):
            return mode
    return None


def replace_link(path, target):
    """Replace only a link or the runner's empty output-directory skeleton."""
    if path.exists() and not path.is_symlink():
        # rmdir cannot remove a native checkpoint or any nonempty file tree.
        for child in sorted(path.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if child.is_symlink() or not child.is_dir():
                raise ValueError(f"Refusing to replace nonempty native output: {path}")
            child.rmdir()
        path.rmdir()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.link")
    tmp.symlink_to(target, target_is_directory=True)
    os.replace(tmp, path)
    sync_dir(path.parent)


def inventory(folder):
    result = {}
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Checkpoint payload must not contain links: {path}")
        if path.is_file() and path.name != "size_complete.json":
            result[path.relative_to(folder).as_posix()] = path.stat().st_size
    required = {WEIGHTS, "size_policy.json", *(
        f"actor/local_shard_checkpoint/checkpoint_rank_{rank}.pt" for rank in (0, 1)
    )}
    if not required.issubset(result) or any(result[key] <= 0 for key in required):
        raise ValueError(f"Incomplete two-rank native checkpoint: {folder}")
    return result


def configure(hot, cold, *, archive_every=1000, reserve_bytes=2 * 1024**3):
    hot, cold = Path(hot).absolute(), Path(cold).absolute()
    if hot == cold or hot.is_relative_to(cold) or cold.is_relative_to(hot):
        raise ValueError("Hot and cold job roots must be separate")
    hot.mkdir(parents=True, exist_ok=True)
    value = dict(version=VERSION, hot=str(hot), cold=str(cold),
                 job=cold.name, archive_every=int(archive_every), reserve_bytes=int(reserve_bytes))
    old = read(hot / CONFIG)
    if old is not None and old != value:
        raise ValueError("Hot storage belongs to a different job or retention recipe")
    if old is None:
        write_json(hot / CONFIG, value)
    return value


def prepare_save(config, logical, step):
    hot, cold = Path(config["hot"]), Path(config["cold"])
    name = f"global_step_{step}"
    if Path(logical).absolute() != cold / "checkpoints" / name or step <= 0:
        raise ValueError("Unexpected checkpoint destination")
    candidates = list(hot.glob("global_step_*/size_complete.json"))
    candidates += list((cold / "checkpoints").glob("global_step_*/size_complete.json"))
    newest = max(candidates, key=lambda m: int(m.parent.name[12:]), default=None)
    if newest is None:
        raise ValueError("First tiered save requires an existing native footprint")
    expected = sum(inventory(newest.parent).values())
    needed = expected + max(config["reserve_bytes"], expected // 10)
    with lock(hot.parent / "capacity.lock"):
        stage = hot / ("." + name + ".writing")
        reserved = 0
        for owner in hot.parent.glob("*/.global_step_*.writing/.save-owner.json"):
            if owner.parent == stage:
                continue
            pending = read(owner, {})
            actual = sum(p.stat().st_size for p in owner.parent.rglob("*") if p.is_file())
            reserved += max(0, pending.get("expected_bytes", 0) - actual)
        if shutil.disk_usage(hot).free - reserved < needed:
            raise OSError(f"Hot disk needs {needed} free bytes plus {reserved} reserved by other saves")
        if (hot / name).exists():
            raise FileExistsError(f"Already published checkpoint: {hot / name}")
        owner = stage / ".save-owner.json"
        previous_owner = read(owner, {})
        if stage.exists() and (previous_owner.get("version"), previous_owner.get("step")) != (VERSION, step):
            raise ValueError(f"Unowned staging directory: {stage}")
        stage.mkdir(exist_ok=True)
        write_json(owner, {"version": VERSION, "step": step, "expected_bytes": expected})
        (stage / "actor").mkdir(exist_ok=True)
    return stage


def commit_save(config, stage, step, started):
    hot, cold = Path(config["hot"]), Path(config["cold"])
    files = inventory(stage)
    for rel in files:
        with (stage / rel).open("rb+") as stream:
            os.fsync(stream.fileno())
    for folder in sorted((p for p in stage.rglob("*") if p.is_dir()),
                         key=lambda p: len(p.parts), reverse=True):
        sync_dir(folder)
    receipt = dict(step=step, stage=config["job"], storage=VERSION, files=files,
                   bytes=sum(files.values()), save_seconds=time.monotonic() - started)
    write_json(stage / "size_complete.json", receipt)
    target = hot / f"global_step_{step}"
    with lock(hot / "metadata.lock"):
        stage.rename(target)
        sync_dir(hot)
        replace_link(cold / "checkpoints" / target.name, target)
        replace_link(hot / "latest", target.name)
    return receipt


def archive_one(config, source, full, destination=None):
    """Resume at committed file boundaries; interrupted current file is rewritten."""
    started = time.monotonic()
    cold = Path(config["cold"])
    marker_bytes = (source / "size_complete.json").read_bytes()
    meta = json.loads(marker_bytes)
    files = meta.get("files") or inventory(source)
    if not isinstance(files, dict):
        files = inventory(source)  # Prior native/host receipt versions remain readable.
    selected = files if full else {key: files[key] for key in (WEIGHTS, "size_policy.json")}
    kind = "resume" if full else "inference"
    dest = Path(destination) if destination is not None else cold / ("checkpoint-archives" if full else "evaluation-weights") / source.name
    fingerprint = hashlib.sha256(marker_bytes).hexdigest()
    expected = dict(version=VERSION, step=meta["step"], kind=kind,
                    source_marker_sha256=fingerprint, files=selected)
    receipt_path = dest / "archive-complete.json"
    if receipt_path.is_file():
        if read(receipt_path) != expected or any((dest / k).stat().st_size != n for k, n in selected.items()):
            raise ValueError(f"Conflicting committed archive: {dest}")
        return dest
    pending = dest.with_name("." + dest.name + ".incoming")
    pending.mkdir(parents=True, exist_ok=True)
    progress_path = pending / "archive-progress.json"
    progress = read(progress_path, dict(source=fingerprint, done=[]))
    if progress["source"] != fingerprint:
        raise ValueError("Archive retry refers to a different native checkpoint")
    progress["done"] = [rel for rel in progress["done"] if rel in selected
                        and (pending / rel).is_file() and (pending / rel).stat().st_size == selected[rel]]
    remaining = sum(n for k, n in selected.items() if k not in progress["done"])
    if shutil.disk_usage(pending).free < remaining + config["reserve_bytes"]:
        raise OSError("Cold disk has insufficient space for the retained archive")
    for rel, size in selected.items():
        target = pending / rel
        if rel in progress["done"] and target.is_file() and target.stat().st_size == size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name("." + target.name + ".copying")
        shutil.copyfile(source / rel, partial)
        if partial.stat().st_size != size:
            raise OSError(f"Short archive copy: {rel}")
        with partial.open("rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(partial, target)
        for parent in (target.parent, *target.parent.parents):
            if parent.is_relative_to(pending):
                sync_dir(parent)
        if rel not in progress["done"]:
            progress["done"].append(rel)
        write_json(progress_path, progress)
    if full:
        write_json(pending / "size_complete.json", meta)
    else:
        write_json(pending / "inference-only.json", dict(step=meta["step"], bytes=selected[WEIGHTS]))
    write_json(pending / "archive-complete.json", expected)
    write_json(pending / "archive-timing.json", dict(
        seconds=time.monotonic()-started, retained_bytes=sum(selected.values()),
        copied_this_attempt_bytes=remaining, kind=kind, step=meta["step"],
    ))
    pending.rename(dest)
    sync_dir(dest.parent)
    return dest


def repair(config):
    """Recover a commit interrupted between directory publication and pointer update."""
    hot, cold = Path(config["hot"]), Path(config["cold"])
    with lock(hot / "metadata.lock"):
        for marker in hot.glob("global_step_*/size_complete.json"):
            if marker.parent.is_symlink() or read(marker).get("storage") != VERSION:
                continue
            logical = cold / "checkpoints" / marker.parent.name
            if not logical.is_symlink():
                replace_link(logical, marker.parent)
        for retired in hot.glob(".global_step_*.retired"):
            meta = read(retired / "size_complete.json", {})
            logical = cold / "checkpoints" / retired.name[1:-8]
            if (not retired.is_symlink() and meta.get("storage") == VERSION and logical.is_symlink()
                    and (logical / "archive-complete.json").is_file()):
                shutil.rmtree(retired)


def refresh_slots(config, scores):
    """Keep the two fast lookup paths current while large archive copies run independently."""
    hot, cold = Path(config["hot"]), Path(config["cold"])
    with lock(hot / "metadata.lock"):
        available = {int(p.parent.name[12:]):p.parent for root in (cold/"checkpoints",hot)
                     for p in root.glob("global_step_*/size_complete.json")}
        if not available:
            return {}
        selected = {"latest":max(available)}
        scored = [s for s in available if str(s) in scores]
        if scored:
            selected["best-loss"] = min(scored,key=lambda s:(scores[str(s)],s))
        for slot, step in selected.items():
            pointer, target = hot / slot, available[step]
            if not pointer.is_symlink() or pointer.resolve() != target.resolve():
                replace_link(pointer, target)
        return selected


def reconcile(config, values):
    """Called by one independent archiver. Publish archive before removing hot data."""
    from statistics import mean
    hot, cold = Path(config["hot"]), Path(config["cold"])
    repair(config)
    candidates = {int(p.parent.name[12:]): p.parent for p in hot.glob("global_step_*/size_complete.json")
                  if not p.parent.is_symlink()}
    if not candidates:
        return dict(pending=0)
    history_path = cold / "checkpoint-loss-history.json"
    scores = read(history_path, {})
    available = {int(p.parent.name[12:]): p.parent for p in
                 (cold / "checkpoints").glob("global_step_*/size_complete.json")}
    available.update(candidates)
    for step in available:
        if step >= 500 and all(i in values for i in range(step - 499, step + 1)):
            scores[str(step)] = mean(values[i] for i in range(step - 499, step + 1))
    write_json(history_path, scores)
    refresh_slots(config, scores)
    index_path = cold / "archive-index.json"
    index = read(index_path, {})
    for step, source in sorted(candidates.items()):
        # Legacy hot copies remain owned by the old strategy, never retired here.
        if read(source / "size_complete.json").get("storage") != VERSION:
            continue
        full = step % config["archive_every"] == 0
        dest = archive_one(config, source, full)
        index[str(step)] = dict(path=str(dest), kind="resume" if full else "inference",
                                bytes=sum(n for n in read(dest / "archive-complete.json")["files"].values()))
        write_json(index_path, index)
    with lock(hot / "metadata.lock"):
        # A new checkpoint may have arrived while copying. Never prune its slots.
        current = {int(p.parent.name[12:]): p.parent for p in hot.glob("global_step_*/size_complete.json")
                   if not p.parent.is_symlink()}
        available = {int(p.parent.name[12:]): p.parent for p in
                     (cold / "checkpoints").glob("global_step_*/size_complete.json")}
        available.update(current)
        for step in available:
            if step >= 500 and all(i in values for i in range(step - 499, step + 1)):
                scores[str(step)] = mean(values[i] for i in range(step - 499, step + 1))
        write_json(history_path, scores)
        latest = max(available)
        scored = [s for s in available if str(s) in scores]
        best = min(scored, key=lambda s: (scores[str(s)], s)) if scored else None
        keep = {latest, best} | {s for s in current if str(s) not in scores}
        replace_link(hot / "latest", available[latest])
        if best is not None:
            replace_link(hot / "best-loss", available[best])
        for step, source in current.items():
            if step in keep:
                continue
            meta = read(source / "size_complete.json")
            if source.parent != hot or source.is_symlink():
                continue
            if meta.get("storage") != VERSION:
                old = read(source / ".size-hot-copy.json", {})
                original = cold / "checkpoints" / source.name
                if old.get("archive") == str(original) and (original / "size_complete.json").is_file() and not original.is_symlink():
                    shutil.rmtree(source)  # Exact ownership rule used by the prior hot-copy rotation.
                continue
            if str(step) not in index:
                continue
            archive = Path(index[str(step)]["path"])
            if not (archive / "archive-complete.json").is_file():
                continue
            logical = cold / "checkpoints" / source.name
            if not logical.is_symlink() or logical.resolve() != source.resolve():
                raise ValueError(f"Unexpected resume pointer: {logical}")
            replace_link(logical, archive)
            retired = hot / ("." + source.name + ".retired")
            source.rename(retired)
            sync_dir(hot)
            shutil.rmtree(retired)
        result = dict(version=VERSION, latest=latest, best=best,
                      latest_path=str(available[latest]), best_path=str(available[best]) if best else None,
                      mean_loss_500=scores.get(str(best)), archive_every=config["archive_every"],
                      pending=sum(str(s) not in index for s, p in current.items()
                                  if read(p / "size_complete.json", {}).get("storage") == VERSION), updated=time.time())
        write_json(hot / "retention.json", result)
    # Release verified old archives first. A full hot disk must never prevent
    # rotation by making promotion of a 51 GiB cold fallback its first action.
    for step in sorted({latest, best} - {None}):
        source = available[step]
        target = hot / source.name
        if target.is_dir():
            continue
        if not any((hot / name).is_symlink() and (hot / name).resolve() == source.resolve()
                   for name in ("latest", "best-loss")):
            continue
        archive_one(config, source, True, destination=target)
        write_json(target / ".size-hot-copy.json", dict(archive=str(source), step=step))
        with lock(hot / "metadata.lock"):
            for slot in ("latest", "best-loss"):
                pointer = hot / slot
                if pointer.is_symlink() and pointer.resolve() == source.resolve():
                    replace_link(pointer, target)
                    result["latest_path" if slot == "latest" else "best_path"] = str(target)
            write_json(hot / "retention.json", result)
    return result


def retire_legacy_cold(config, result, preserve_weights):
    """Retain the old native-cold 500/1000 policy during trial or fallback."""
    cold = Path(config["cold"])
    scores = read(cold / "checkpoint-loss-history.json", {})
    keep = {result.get("latest"), result.get("best")}
    if result.get("best") is None:
        return
    for marker in (cold / "checkpoints").glob("global_step_*/size_complete.json"):
        source = marker.parent
        step = int(source.name[12:])
        if source.is_symlink() or step in keep or step % config["archive_every"] == 0 or str(step) not in scores:
            continue
        meta, policy = read(marker), read(source / "size_policy.json", {})
        if (step <= 0 or step % 500 or meta.get("stage") != config["job"]
                or meta.get("step") != step or policy.get("update_scope") != "action_expert"):
            raise ValueError(f"Unexpected native-cold checkpoint: {source}")
        preserve_weights(cold, source, step)
        retired = source.with_name("." + source.name + ".retired")
        source.rename(retired)
        sync_dir(source.parent)
        shutil.rmtree(retired)
