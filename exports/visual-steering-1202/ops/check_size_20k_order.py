"""Exercise the real queue with temporary receipts and no simulation or training."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import size_experiment_queue as q
import size_after_feedback as after


def main():
    calls=[]
    with TemporaryDirectory() as directory, ExitStack() as ctx:
        root=Path(directory)
        state=root/"state"
        evaluation=root/"eval"
        for key,value in (("STATE",state),("OUT",root),("EVALUATION",evaluation)):
            ctx.enter_context(patch.object(q,key,value))

        def train(stage,length,steps):
            assert steps==q.SORTING_STEPS==30_000
            name="action-expert-raw" if stage=="raw" else f"prompt-task-{length}"
            folder=root/"training"/name
            q.save(folder/f"checkpoints/global_step_{steps}/size_complete.json",{"step":steps})
            calls.append(("train",name))
            return folder

        def both(label,model):
            assert model==q.BASE if label==q.seen_label("base") else (model/"size_complete.json").is_file()
            for branch in ("A","B"):
                calls.append(("evaluate",label,branch))
                q.save(evaluation/label/"formal"/branch/"summary.json",dict(n=96,success=72))
        ctx.enter_context(patch.object(q,"train",train))
        ctx.enter_context(patch.object(q,"select_by_loss",lambda folder:None))
        ctx.enter_context(patch.object(q,"both",both))
        ctx.enter_context(patch.object(q,"cohort",lambda split,label:(root/"bank.json",{"seeds":list(range(96))})))
        ctx.enter_context(patch.object(q.subprocess,"run",lambda args,**kwargs:calls.append((Path(args[-1]).name,args[3] if len(args)>3 else None))))
        q.save(evaluation/"previous"/"formal"/"A"/"summary.json",dict(n=96))
        q.save(evaluation/"partial"/"formal"/"A"/"summary.json",dict(n=5))
        q.run()
        assert [row[0] for row in calls] == (
            ["train"]*4+["evaluate"]*10+["--index-only"]*6+["--success-only"]*6+["--recover-remaining"]*6+["size_after_feedback.py"])
        assert calls[4:6]==[("evaluate",q.seen_label("base"),b) for b in ("A","B")]
        assert all("partial" not in row for row in calls)
        assert q.read(state/"queue.json")["guidance"]=="awaiting_decision"
        for key,value in (("STATE",state),("OUT",root),("EVALUATION",evaluation)):
            ctx.enter_context(patch.object(after,key,value))
        seeds=list(range(384000,384096))
        q.save(evaluation/"seeds-formal-sorting.json",{"seeds":seeds})
        roster=q.read(root/"feedback"/f"sorting-{q.SORTING_STEPS}-sources.json")["labels"]
        for label in roster:
            q.save(root/"feedback"/label/"round-complete.json",dict(unique=1,handled=1))
            q.save(root/"feedback"/label/"progress.json",dict(results={label:"natural_success"}))
        for job in after.JOBS:
            q.save(root/"training"/job/"fit-curve.json",dict(step_losses=[[i,1/i] for i in range(q.SORTING_STEPS-1499,q.SORTING_STEPS+1)]))
            for branch in ("A","B"):
                q.save(evaluation/q.seen_label(f"{job}-step-{q.SORTING_STEPS}")/"formal"/branch/"summary.json",dict(n=96,success=72))
        from unittest.mock import Mock
        resume=Mock(return_value=dict(state="resumed",checkpoint="global_step_10"))
        ctx.enter_context(patch("size_gpu_handoff.resume",resume))
        receipt=after.handoff()
        assert after.handoff()==receipt and resume.call_count==1
        result=q.read(root/"feedback/decision-review.json")
        assert result["slots_2_to_4"]=="await_user" and len(result["experts"])==4
        assert result["experts"]["prompt-task-32"]["mean_losses"][0] > result["experts"]["prompt-task-32"]["mean_losses"][-1]
        print("4 final checkpoints -> 10 evaluations of 96 -> 6 sealed cohorts -> three loss windows -> one GRPO handoff; slots 2-4 wait")


if __name__=="__main__":
    main()
