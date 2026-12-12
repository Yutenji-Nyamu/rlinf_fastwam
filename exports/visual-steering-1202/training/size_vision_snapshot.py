"""Persist an immutable, complete three-camera bank. No disk I/O in the hot path."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

FAST = Path("/data/chenyiteng/models/size-ranking-1207/vision-bank-v1")
CHUNK = 16 * 1024 * 1024


def stream_sha(source, output=None):
    digest = hashlib.sha256()
    with source.open("rb") as reader:
        for buf in iter(lambda: reader.read(CHUNK), b""):
            digest.update(buf)
            if output is not None:
                output.write(buf)
    return digest.hexdigest()


def snapshot(folder, directory=FAST):
    """Publish only after a full reread. Published frames are immutable in SharedFrames."""
    started = time.monotonic()
    folder, directory = Path(folder), Path(directory)
    identity = (folder / "identity.json").read_bytes()
    meta = json.loads(identity)
    key = hashlib.sha256(identity).hexdigest()
    assert key == folder.name and meta["dtype"] == "bfloat16"
    n = meta["frames"] * len(meta["cameras"])
    h, w = meta["shape"]
    size = n * h * w * 2
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    final = directory / key
    with (directory / (key + ".lock")).open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder/"ready.u8").read_bytes() != bytes([1]) * n:
            raise ValueError("Cannot snapshot an incomplete vision bank")
        source = folder / "features.bf16"
        if source.stat().st_size != size:
            raise ValueError("Incorrect feature length")
        if final.exists():
            spec = json.loads((final/"snapshot.json").read_bytes())
            data = final / "features.bf16"
            if (spec["key"] == key and spec["bytes"] == size == data.stat().st_size and
                    (final / "identity.json").read_bytes() == identity and
                    spec["sha256"] == stream_sha(data)):
                return dict(spec, reused=True)
            raise ValueError("Inconsistent existing snapshot")
        with tempfile.TemporaryDirectory(dir=directory, prefix=key + ".tmp-") as temp:
            stage = Path(temp) / "bank"
            stage.mkdir(mode=0o700)
            data = stage / "features.bf16"
            with data.open("xb") as output:
                os.posix_fallocate(output.fileno(), 0, size)
                sha = stream_sha(source, output)
                output.flush()
                os.fsync(output.fileno())
            if data.stat().st_size != size or stream_sha(data) != sha:
                raise IOError("Feature copy verification failed")
            spec = dict(key=key, bytes=size, frames=meta["frames"], views=n, sha256=sha,
                        save_verify_s=time.monotonic()-started)
            for name, value in [("identity.json", identity), ("snapshot.json", json.dumps(spec).encode())]:
                with (stage/name).open("xb") as f:
                    f.write(value)
                    f.flush()
                    os.fsync(f.fileno())
            stage.rename(final)
            return spec


def restore_empty(bank, directory=FAST):
    """Called under the bank's writer lock. Failure leaves all readiness flags down."""
    root = Path(directory) / bank.key
    if bank.ready.any() or not root.is_dir():
        return False
    started = time.monotonic()
    try:
        spec = json.loads((root/"snapshot.json").read_bytes())
        data = root / "features.bf16"
        if not (spec["key"] == bank.key and spec["views"] == bank.ready.size and
                spec["bytes"] == data.stat().st_size == bank.features.nbytes and
                (root/"identity.json").read_bytes() == (bank.folder/"identity.json").read_bytes()):
            raise ValueError("Bank metadata mismatch")
        with (bank.folder/"features.bf16").open("r+b") as dest:
            if stream_sha(data, dest) != spec["sha256"]:
                raise ValueError("Vision bank checksum mismatch")
        bank.ready[:] = 1
        print(f"Restored {bank.total} frozen vision rows in {time.monotonic()-started:.2f}s", flush=True)
        return True
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Vision restore skipped, filling from original images: {exc}", flush=True)
        return False
