"""Exercise the real queue with temporary receipts and no simulation or training."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import size_experiment_queue as q


def main():
    calls=[]
    with TemporaryDirectory() as directory, ExitStack() as ctx:
        root=Path(directory)
        state=root/"state"
        evaluation=root/"eval"
        for key,value in (("STATE",state),("OUT",root),("EVALUATION",evaluation)):
            ctx.enter_context(patch.object(q,key,value))

        def train(stage,length,steps):
            assert steps==20000
            name="action-expert-raw" if stage=="raw" else f"prompt-task-{length}"
            folder=root/"training"/name
            q.save(folder/"checkpoints/global_step_20000/size_complete.json",{"step":steps})
            calls.append(("train",name))
            return folder

        def both(label,model):
            assert (model/"size_complete.json").is_file()
            for branch in ("A","B"):
                calls.append(("evaluate",label,branch))
                q.save(evaluation/label/"formal"/branch/"summary.json",dict(n=96))
        ctx.enter_context(patch.object(q,"train",train))
        ctx.enter_context(patch.object(q,"select_by_loss",lambda folder:None))
        ctx.enter_context(patch.object(q,"both",both))
        ctx.enter_context(patch.object(q,"cohort",lambda split,label:(root/"bank.json",{"seeds":list(range(96))})))
        ctx.enter_context(patch.object(q.subprocess,"run",lambda args,**kwargs:calls.append((args[-1],args[3]))))
        q.save(evaluation/"previous"/"formal"/"A"/"summary.json",dict(n=96))
        q.save(evaluation/"partial"/"formal"/"A"/"summary.json",dict(n=5))
        q.run()
        assert [row[0] for row in calls] == (
            ["train"]*4+["evaluate"]*8+["--index-only"]*5+["--success-only"]*5+["--recover-remaining"]*5)
        assert all("partial" not in row for row in calls)
        assert q.read(state/"queue.json")["guidance"]=="awaiting_decision"
        print("4 final checkpoints -> 8 evaluations of 96 -> 5 complete cohorts indexed -> successes -> recovery")


if __name__=="__main__":
    main()
