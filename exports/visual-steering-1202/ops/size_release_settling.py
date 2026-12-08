"""Replay an admitted release and observe support after the first native success, outside the training trace."""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from size_dev_recovery import native_attempt, read, save
from size_runtime import AP, B, OUT, environment


def verify(case, root):
    from size_dev_teacher import SizeTeacher
    root.mkdir(parents=True)
    admitted = read(case/"feedback.json")["pools"]["recovery"]
    original = Path(admitted["root"]).parents[1]
    success = read(original/"native-success.json")
    entry = read(original/"entry.json")
    original_complete = SizeTeacher.complete
    samples = []

    def observed(teacher):
        original_complete(teacher)
        task = teacher.task
        if not task.eval_success or task.take_action_cnt != success["prefix"] + success["executed_actions"]:
            raise RuntimeError("Original native endpoint did not reproduce")
        entity = task.block1.actor
        initial = np.asarray(teacher.initial["xyz"])
        for tick in range(181):
            if tick:
                task.scene.step()
            if tick not in (0, 15, 60, 120, 180):
                continue
            xyz = teacher.xyz()
            others = []
            for contact in task.scene.get_contacts():
                if not len(contact.points):
                    continue
                a,b = [body.entity for body in contact.bodies]
                if a == entity or b == entity:
                    others.append((b if a == entity else a).name)
            samples.append(dict(tick=tick, xyz=xyz.tolist(), large_contacts=sorted(set(others)),
                                heights_above_reset_mm=np.round((xyz[:,2]-initial[:,2])*1000,2).tolist(),
                                native_success=bool(task.check_success())))

    with patch.object(SizeTeacher, "complete", observed):
        native_attempt(Path(success["source"]), root, entry)
    save(root/"settling.json",dict(seed=success["seed"], recorded_corrective_actions=success["executed_actions"],
                                   prefix=success["prefix"], extra_robot_commands=0, samples=samples))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene")
    cli.add_argument("gpu", type=int, choices=(5,6))
    cli.add_argument("--worker", action="store_true")
    args = cli.parse_args()
    if not args.worker:
        os.chdir(B/"rpent")
        os.execve(AP,[AP,"-uB",__file__,args.scene,str(args.gpu),"--worker"],environment(args.gpu))
    root = OUT/"checks"/("settling-"+args.scene)
    verify(OUT/"feedback/cases"/args.scene,root)
