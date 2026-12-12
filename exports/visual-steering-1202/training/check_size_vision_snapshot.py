"""Small CPU checks for the real SharedFrames constructor and disk recovery."""
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import size_shared_vision as sv
from size_vision_snapshot import snapshot, restore_empty


def check():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        disk = root/"ssd"
        meta = dict(frames=4, shape=[3, 5], cameras=["h","l","r"], dtype="bfloat16")
        new = lambda name, identity=meta: sv.SharedFrames(root/name, identity, shape=(3,5))
        src = new("a")
        src.features[:] = np.arange(src.features.size).reshape(src.features.shape)
        src.ready[:3] = 1
        try:
            snapshot(src.folder, disk)
        except ValueError:
            pass
        else:
            raise AssertionError("incomplete bank accepted")
        src.ready[:] = 1
        snapshot(src.folder, disk)
        assert snapshot(src.folder, disk)["reused"]
        with patch.object(sv, "HOST_BANK", root/"b"), patch("size_vision_snapshot.restore_empty",
                                                            side_effect=lambda bank: restore_empty(bank, disk)):
            restored = new("b")
            assert restored.initial_frames == 4 and np.array_equal(src.features, restored.features)
        different = new("changed", dict(meta, vision_sha256="different"))
        assert not restore_empty(different, disk) and not different.ready.any()
        with (disk/src.key/"features.bf16").open("r+b") as out:
            out.write(b"xx")
        blank = new("c")
        assert not restore_empty(blank, disk) and not blank.ready.any()
        assert not restore_empty(restored, disk) and np.array_equal(src.features, restored.features)
        print("PASS incomplete, reuse, constructor, mismatch, checksum, live rows")


if __name__ == "__main__":
    check()
