"""Opt-in alternative to the two GAR selection CLIs. No change to their defaults."""
from contextlib import contextmanager
from pathlib import Path
import tempfile
from unittest.mock import patch

import size_experiment_queue as q
import gar_eval117 as autonomous
import gar_matrix119 as guided
from gar_speed130e import ACCEL, HOOK
from sim_te109_native import stage as bare_stage


def accelerate(path):
    src = path.read_text()
    if src.count(HOOK) != 1:
        raise ValueError("Recheck the three-planner cabinet entry")
    src = src.replace(HOOK, HOOK + ACCEL)
    compile(src, str(path), "exec")
    path.write_text(src)


@contextmanager
def entry(use_guidance):
    if use_guidance:
        original = guided.stage

        def stage(dst, budget):
            original(dst, budget)
            accelerate(dst / "episode119.py")

        with patch.object(guided, "stage", stage):
            yield guided.select
    else:
        with tempfile.TemporaryDirectory(prefix="gar-ae-fast-") as root:
            dst = Path(root)
            bare_stage(dst, "control")
            accelerate(dst / "run.py")
            with patch.object(q, "OPS", dst):
                yield autonomous.select


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["select"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("checkpoints", nargs=3, type=Path)
    args = p.parse_args()
    phases = {q.read(c / "size_policy.json")["gar_guided"] for c in args.checkpoints}
    if len(phases) != 1:
        raise ValueError("One GAR phase per selection")
    with entry(phases.pop()) as select:
        select(args.output, args.checkpoints)
