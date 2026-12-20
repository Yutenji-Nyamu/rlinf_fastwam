"""GAR prefix K/V for one host. No GPU operations, training state or checkpoint writes."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import stat

import numpy as np
import torch


SHAPE = (18, 2, 1, 968, 256)
ROW_BYTES = math.prod(SHAPE) * 2
RECORD = 33  # one commit byte followed by a digest of the row inputs


def digest(key):
    h = hashlib.sha256()
    h.update(int(key[0]).to_bytes(8, "little"))
    for item in key[1:]:
        h.update(len(item).to_bytes(4, "little"))
        h.update(item)
    return h.digest()


def identity(worker, namespace):
    """Use only the exact frozen base verified during compact restore or parent import."""
    from gar_checkpoint125 import FORMAT, WEIGHTS
    from gar_cache124 import gemma
    cfg = worker.cfg
    source = cfg.runner.resume_dir or cfg.actor.gar_parent
    if not source or cfg.data.size_task != "put_object_cabinet":
        raise ValueError("Cross-run reuse needs a verified drawer GAR checkpoint")
    # expand_weights has already compared all 604 frozen tensors to the digest.
    # Only reread the metadata (no second tensor load or hash of the model).
    payload = torch.load(Path(source) / WEIGHTS, map_location="cpu", mmap=True, weights_only=True)
    if payload.get("gar_format") != FORMAT or len(payload["frozen_sha256"]) != 64:
        raise ValueError("Expected validated compact GAR weights")
    images = worker.frame_features.shared
    if images is None or images.total != 13460 or worker.frame_features.disabled:
        raise ValueError("No validated immutable image bank")
    return dict(version=1, scope=namespace, frames=images.total, vision=images.key,
                manifest=hashlib.sha256(Path(cfg.data.size_manifest).read_bytes()).hexdigest(),
                frozen=payload["frozen_sha256"], gemma=hashlib.sha256(Path(gemma.__file__).read_bytes()).hexdigest(),
                cuda=torch.version.cuda, torch=str(torch.__version__), mode="cache_full",
                shape=SHAPE, dtype="bfloat16", micro=16, queries=1018)


def buffer(tensor):
    if (tensor.device.type != "cpu" or tensor.dtype != torch.bfloat16
            or tuple(tensor.shape) != SHAPE or not tensor.is_contiguous()):
        raise ValueError("Invalid GAR prefix row")
    return memoryview(tensor.view(torch.uint8).numpy()).cast("B")


class SharedPrefix:
    """Immutable slots. An uncommitted slot may be safely overwritten after a crash."""
    def __init__(self, root, spec):
        meta = json.dumps(spec, sort_keys=True).encode()
        self.name = hashlib.sha256(meta).hexdigest()
        self.total = int(spec["frames"])
        self.written = self.conflicts = 0
        self.failed = None
        folder = Path(root) / self.name
        for directory in (Path(root), folder):
            directory.mkdir(mode=0o700, exist_ok=True)
            st = directory.lstat()
            if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
                raise PermissionError("Unsafe GAR shared memory directory")
        fd = os.open(folder / "ready", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        self.index = os.fdopen(fd, "r+b", buffering=0)
        with self.lock(fcntl.LOCK_EX):
            tag = folder / "identity.json"
            data = folder / "prefix.bf16"
            if not tag.exists():
                # Sparse files consume tmpfs only as new rows are successfully written.
                self.index.truncate(0)
                self.index.truncate(RECORD * self.total)
                with data.open("wb") as f:
                    f.truncate(self.total * ROW_BYTES)
                tmp = tag.with_suffix(".tmp")
                tmp.write_bytes(meta)
                tmp.replace(tag)
            if (tag.read_bytes() != meta or data.stat().st_size != self.total * ROW_BYTES
                    or os.fstat(self.index.fileno()).st_size != RECORD * self.total):
                raise ValueError("Bad GAR shared memory layout")
            self.data = data.open("r+b", buffering=0)
            self.view = np.memmap(data, mode="r", dtype=np.uint16, shape=(self.total, *SHAPE))
            self.initial = len(self)

    @contextmanager
    def lock(self, mode):
        fcntl.flock(self.index, mode)
        try:
            yield
        finally:
            fcntl.flock(self.index, fcntl.LOCK_UN)

    def __len__(self):
        return os.pread(self.index.fileno(), RECORD * self.total, 0)[::RECORD].count(1)

    def _read(self, frame):
        if not 0 <= frame < self.total:
            raise ValueError("Non-drawer frame outside GAR shared bank")
        record = os.pread(self.index.fileno(), RECORD, frame * RECORD)
        if len(record) != RECORD or record[0] not in (0, 1):
            raise OSError("Incomplete GAR prefix index")
        return record[1:] if record[0] else None

    def fail(self, exc):
        self.failed = repr(exc)
        print("gar_shared130 disabled, using native computation:", self.failed, flush=True)

    def prepare(self, keys, stage):
        """Before the existing rank vote. A local read failure forces a native step on both."""
        if self.failed:
            return False, {}
        missing = {}
        try:
            conflict = False
            with self.lock(fcntl.LOCK_SH):
                for i, key in enumerate(keys):
                    value = self._read(key[0])
                    if value is None:
                        missing[key] = i
                    elif value != digest(key):
                        self.conflicts += 1
                        conflict = True
            if missing or conflict:
                return False, missing
            # Published slots never change, so readers do not hold the lock while copying.
            if os.fstat(self.data.fileno()).st_size != self.total * ROW_BYTES:
                raise OSError("Truncated shared GAR prefix bank")
            for key, dest in zip(keys, stage.view(torch.uint16).numpy(), strict=True):
                np.copyto(dest, self.view[key[0]])
            return True, {}
        except (OSError, ValueError) as exc:
            self.fail(exc)
            return False, {}

    def update(self, rows):
        try:
            for key, row in rows:
                slot = key[0]
                start = slot * RECORD
                with self.lock(fcntl.LOCK_EX):
                    if self._read(slot) is not None:
                        continue
                    if os.pwrite(self.data.fileno(), buffer(row), slot * ROW_BYTES) != ROW_BYTES:
                        raise OSError("Short GAR prefix write")
                    index = self.index.fileno()
                    if (os.pwrite(index, digest(key), start + 1) != RECORD - 1 or
                            os.pwrite(index, b"\x01", start) != 1):
                        raise OSError("Incomplete GAR prefix commit")
                    self.written += 1
        except (OSError, ValueError) as exc:
            self.fail(exc)

    def report(self):
        return dict(shared130=True, prefix_key=self.name, initial_entries=self.initial,
                    rank_writes=self.written, conflicts=self.conflicts, error=self.failed,
                    allocated_bytes=os.fstat(self.data.fileno()).st_blocks * 512)


def open_bank(worker, namespace):
    return SharedPrefix(Path("/dev/shm") / f"gar-kv130-{os.getuid()}", identity(worker, namespace))
