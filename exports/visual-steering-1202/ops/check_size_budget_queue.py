"""Check the issued training commands, paired evaluation order and the final handoff."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import size_experiment_queue as queue


def main():
    calls = []
    pairs = []
    budgets = {"action-expert-raw": 50000, "prompt-task-32": 40000, "prompt-task-8": 30000,
               "prompt-task-16": 20000, "prompt-task-256-cspd-adamw": 50000,
               "prompt-task-256-cspd-muon": 50000}
    names = ("base", "action-expert-raw", "prompt-task-32", "prompt-task-16", "prompt-task-8",
             "prompt-task-256-cspd-adamw", "prompt-task-256-cspd-muon")
    after = []
    preflight = []

    def launch(cmd, **kwargs):
        if Path(cmd[2]).name == "size_fixed_official96.py":
            assert len(calls) == 4 and not pairs
            assert Path(cmd[3]) == queue.TRAIN_TEXT_BANK
            preflight.append(len(calls))
            return
        if Path(cmd[2]).name == "size_gpu_handoff.py":
            assert cmd[-1] == "resume" and len(pairs) == len(names)
            after.append("grpo")
            return
        assert Path(cmd[2]).name == "size_train.py" and "--feedback" not in cmd
        folder = Path(cmd[cmd.index("--output") + 1])
        steps = int(cmd[cmd.index("--steps") + 1])
        assert steps == budgets[folder.name]
        if folder.name == "prompt-task-256-cspd-adamw":
            assert tuple(pairs) == names[:5]
        if folder.name == "prompt-task-256-cspd-muon":
            assert tuple(pairs) == names[:6]
            assert cmd[cmd.index("--prompt-peak-lr")+1] == "0.05"
        if "-cspd-" in folder.name:
            assert folder.name.endswith(cmd[cmd.index("--prompt-recipe")+1])
        assert int(cmd[cmd.index("--save-every")+1]) == (500 if "action-expert" in folder.name else 100)
        calls.append(folder.name)
        queue.save(folder/"checkpoints"/f"global_step_{steps}"/"size_complete.json", {"step": steps})

    def pair(label, path, condition, split):
        assert (condition,split)==("A","formal")
        name = names[len(pairs)]
        assert preflight == [4]
        assert len(calls) == (4 if len(pairs) < 5 else 5 if len(pairs) == 5 else 6)
        expected = "base" if name=="base" else f"{name}-step-{budgets[name]}"
        assert label == expected + queue.TRAIN_TEXT_PROTOCOL
        if name == "base":
            assert path == queue.BASE
        else:
            assert path.parent.parent.name == name and path.name == f"global_step_{budgets[name]}"
        pairs.append(name)

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        with (patch.object(queue, "OUT", root), patch.object(queue, "STATE", root/"state"),
              patch.object(queue, "evaluate", side_effect=pair), patch.object(queue, "select_by_loss"),
              patch.object(queue.subprocess, "run", side_effect=launch)):
            queue.run()
            plan = queue.read(root/"state"/"sorting-plan.json")
            assert plan["data_processing"]=="off_queue" and not (root/"feedback").exists()
            assert plan["evaluation"]["conditions"]==["A"] and plan["evaluation"]["seeds"]==96
            assert after == ["grpo"]
    print(json.dumps(dict(budgets=budgets, paired_order=pairs, conditions=["A"], scenes=96, official_preflight=1,
                          data_processing=False, after=after)))


if __name__ == "__main__":
    main()
