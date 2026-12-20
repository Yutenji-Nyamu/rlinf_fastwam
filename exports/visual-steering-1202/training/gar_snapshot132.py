"""One immutable single-volume snapshot for GAR. No pickle, CUDA, SSH or training imports."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import shutil
import stat
import tempfile
import time

COUNT = 13460
ROW = 17842176
RECORD = 33
CHUNK = 8 * 1024**2
GIB = 1024**3


def require(ok, why):
    if not ok:
        raise ValueError(why)


def paths(key):
    require(re.fullmatch(r"[0-9a-f]{64}", key), "Invalid key")
    user = pwd.getpwuid(os.getuid()).pw_name
    ram = Path("/dev/shm") / f"gar-kv130-{os.getuid()}"
    return ram / key, Path("/home") / user / "gar-kv132" / key


def private(path, create=False):
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    s = path.lstat()
    require(path.resolve() == path and stat.S_ISDIR(s.st_mode) and s.st_uid == os.getuid()
            and not s.st_mode & 0o077, f"Unsafe cache directory {path.name}")


def filecheck(path, size=None):
    s = path.lstat()
    require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and s.st_uid == os.getuid()
            and (size is None or s.st_size == size), f"Unsafe file {path.name}")
    return s


def sha(data):
    return hashlib.sha256(data).hexdigest()


def syncdir(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def metadata(folder, key):
    filecheck(folder / "identity.json")
    filecheck(folder / "ready", COUNT * RECORD)
    tag = (folder / "identity.json").read_bytes()
    idx = (folder / "ready").read_bytes()
    spec = json.loads(tag)
    require(sha(tag) == key and spec["dtype"] == "bfloat16" and spec["frames"] == COUNT
            and spec["shape"] == [18, 2, 1, 968, 256], "Identity mismatch")
    require(idx[::RECORD] == b"\x01" * COUNT, "Incomplete snapshot")
    return tag, idx


def stream(src, offset, length, dest=None, target=0):
    digest = hashlib.sha256()
    for pos in range(0, length, CHUNK):
        n = min(CHUNK, length - pos)
        block = os.pread(src, n, offset + pos)
        require(len(block) == n, "Short read")
        digest.update(block)
        if dest is not None:
            require(os.pwrite(dest, block, target + pos) == n, "Short write")
    return digest.hexdigest()


def copy_bank(source, target, key, expected=None):
    tag, idx = metadata(source, key)
    size = COUNT * ROW
    path = source / "prefix.bf16"
    before = filecheck(path, size)
    out = target / path.name
    with path.open("rb", buffering=0) as src, out.open("xb", buffering=0) as dst:
        digest = stream(src.fileno(), 0, size, dst.fileno())
        os.fsync(dst.fileno())
        if expected is None:
            os.posix_fadvise(dst.fileno(), 0, size, os.POSIX_FADV_DONTNEED)
    after = filecheck(path, size)
    require((before.st_dev, before.st_ino, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_mtime_ns)
            and metadata(source, key) == (tag, idx), "Source changed")
    filecheck(out, size)
    manifest = dict(version=1, key=key, index=sha(idx), payload=digest, size=size)
    if expected is None:
        print("Saved. Reading entire payload back.", time.ctime(), flush=True)
        with out.open("rb", buffering=0) as check:
            require(stream(check.fileno(), 0, size) == digest, "Readback failed")
            os.posix_fadvise(check.fileno(), 0, size, os.POSIX_FADV_DONTNEED)
        write(target / "manifest.json", json.dumps(manifest, sort_keys=True).encode())
        require(json.loads((target / "manifest.json").read_bytes()) == manifest, "Bad manifest")
    else:
        require(expected == manifest, "Snapshot digest mismatch")
    write(target / "identity.json", tag)
    write(target / "ready", idx)
    require(metadata(target, key) == (tag, idx), "Metadata readback failed")
    syncdir(target)
    return manifest


def transfer(key, restore=False):
    live, disk = paths(key)
    source, target = (disk, live) if restore else (live, disk)
    if restore and (live.exists() or not (disk / "manifest.json").is_file()):
        print("Existing bank or no snapshot. Keep normal GAR startup.")
        return
    private(source.parent)
    private(source)
    private(target.parent, True)
    require(os.path.ismount(disk.parents[2]), "Fast volume not mounted")
    with (target.parent / ".snapshot132.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.lexists(target):
            print("Will not replace an existing bank.")
            return
        free = shutil.disk_usage(target.parent).free
        expected = None
        if restore:
            filecheck(disk / "manifest.json")
            expected = json.loads((disk / "manifest.json").read_bytes())
            require(isinstance(expected, dict) and expected.get("key") == key, "Wrong snapshot")
            available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024
            if min(available, free) < COUNT * ROW + 32 * GIB:
                print("Use normal on-demand filling. Insufficient spare memory.")
                return
        else:
            require(free >= COUNT * ROW + 96 * GIB, "Keep checkpoint space")
        with tempfile.TemporaryDirectory(prefix=".transfer-", dir=target.parent) as stage:
            folder = Path(stage) / "bank"
            folder.mkdir(mode=0o700)
            print("Starting", time.ctime(), "target", target, flush=True)
            manifest = copy_bank(source, folder, key, expected)
            # Atomic publication without replacing a concurrent live bank.
            import ctypes
            f = ctypes.CDLL(None, use_errno=True).renameat2
            if f(-100, os.fsencode(folder), -100, os.fsencode(target), 1) != 0:
                raise OSError(ctypes.get_errno(), "Could not publish bank")
            syncdir(target.parent)
            print("verified", time.ctime(), manifest, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("save", "restore"))
    parser.add_argument("key")
    args = parser.parse_args()
    transfer(args.key, restore=args.action == "restore")
