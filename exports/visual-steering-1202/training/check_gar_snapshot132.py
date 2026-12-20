"""Linux integration test on a private 6-row replica. Never writes to a live key."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import importlib.util

spec = importlib.util.spec_from_file_location("snapshot", Path(__file__).with_name("gar_snapshot132.py"))
snap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snap)


def run(key):
    os.umask(0o077)
    live, disk = snap.paths(key)
    meta, index = snap.metadata(live, key)
    rows = [0, 1, 6729, 6730, 11001, snap.COUNT - 1]
    with tempfile.TemporaryDirectory(dir=live.parent) as ram, tempfile.TemporaryDirectory(dir=disk.parent.parent) as fast:
        root = Path(ram)
        info = json.loads(meta)
        info["frames"] = snap.COUNT = len(rows)
        small_meta = json.dumps(info, sort_keys=True).encode()
        test_key = hashlib.sha256(small_meta).hexdigest()
        source = root / "original"
        dest = root / "restored"
        replica = Path(fast) / test_key
        source.mkdir(mode=0o700)
        snap.paths = lambda k: (source, replica)
        snap.write(source / "identity.json", small_meta)
        snap.write(source / "ready", b"".join(index[i * snap.RECORD:(i + 1) * snap.RECORD] for i in rows))
        with (live / "prefix.bf16").open("rb") as src, (source / "prefix.bf16").open("xb") as out:
            for i in rows:
                src.seek(i * snap.ROW)
                out.write(src.read(snap.ROW))
        snap.transfer(test_key)
        snap.paths = lambda k: (dest, replica)
        with (replica / "prefix.bf16").open("r+b") as payload:
            first = payload.read(1)
            payload.seek(0)
            payload.write(bytes([first[0] ^ 1]))
        try:
            snap.transfer(test_key, True)
            raise AssertionError("Corrupt snapshot accepted")
        except ValueError as exc:
            assert "digest mismatch" in str(exc)
        assert not dest.exists()
        with (replica / "prefix.bf16").open("r+b") as payload:
            payload.write(first)
        snap.transfer(test_key, True)
        for name in ("identity.json", "ready", "prefix.bf16"):
            assert (source / name).read_bytes() == (dest / name).read_bytes()
        inode = (dest / "prefix.bf16").stat().st_ino
        snap.transfer(test_key, True)
        assert (dest / "prefix.bf16").stat().st_ino == inode
        print("PASS", len(rows), "rows", len(rows) * snap.ROW, "bytes, corrupt blocked, restored equal, warm untouched")


if __name__ == "__main__":
    run(sys.argv[1])
