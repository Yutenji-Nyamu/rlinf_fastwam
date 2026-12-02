"""Task-scoped checkpoint completion/resume; original SFTRunner does training."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time

MARKER = "sft-complete.json"


def checkpoint_files(path: Path) -> list[Path]:
    actor = path / "actor"
    return [actor / "model_state_dict/full_weights.pt", *[
        actor / "local_shard_checkpoint" / f"checkpoint_rank_{rank}.pt" for rank in (0, 1)
    ]]


def complete(path: Path) -> bool:
    if path.is_symlink() or not path.name.startswith("global_step_") or not path.name[12:].isdigit():
        return False
    if not (path / MARKER).is_file():
        return False
    record = json.loads((path / MARKER).read_text())
    return record["step"] == int(path.name[12:]) and all(p.is_file() and p.stat().st_size > 0 for p in checkpoint_files(path))


def latest_complete(root: Path) -> Path | None:
    candidates = [path for path in root.glob("global_step_*") if complete(path)]
    return max(candidates, key=lambda path: int(path.name[12:]), default=None)


def install_checkpoint_rotation(runner_class, expected_root: Path):
    """Adapt Dojo's save-complete-then-rotate hook to this SFT output only."""
    root = expected_root.resolve()
    original_save = runner_class._save_checkpoint

    def save_complete(self, is_best: bool = False):
        original_save(self, is_best=is_best)
        if is_best:
            return
        actual_root = (Path(self.cfg.runner.logger.log_path) / self.cfg.runner.logger.experiment_name / "checkpoints").resolve()
        assert actual_root == root
        current = root / f"global_step_{self.global_step}"
        assert not current.is_symlink() and current.resolve().parent == root
        files = checkpoint_files(current)
        assert all(path.is_file() and path.stat().st_size > 0 for path in files), files
        pending = current / ".sft-complete.next"
        pending.write_text(json.dumps({"step": self.global_step, "time": time.time(),
                                      "files": {str(path.relative_to(current)): path.stat().st_size for path in files}}))
        os.replace(pending, current / MARKER)
        # Same pattern as the accepted Dojo rotate_latest: only completed
        # checkpoints, after replacement has fully saved; no partial dirs.
        removed = []
        for old in root.glob("global_step_*"):
            if old != current and complete(old):
                assert old.resolve().parent == root and not old.is_symlink()
                removed.append(str(old))
                shutil.rmtree(old)
        with (root / "rotation.jsonl").open("a") as stream:
            stream.write(json.dumps({"kept": str(current), "removed": removed, "time": time.time()}) + "\n")

    runner_class._save_checkpoint = save_complete
