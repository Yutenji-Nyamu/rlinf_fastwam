"""Exercise the production queue's training requests without allocating a GPU."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import size_experiment_queue as queue


def main():
    calls=[]
    with tempfile.TemporaryDirectory() as scratch:
        root=Path(scratch)
        queue.save(root/"harness-acceptance.json",{"ready":True})
        old_steps={"action-expert-raw":5000,"prompt-task-8":4500,"prompt-task-16":5000,"prompt-task-32":4900}
        for job,step in old_steps.items():
            folder=root/"training"/job
            rows=[dict(step=s,mean_loss_500=0.01 if s==step else .02,
                       checkpoint=str(folder/"checkpoints"/f"global_step_{s}")) for s in sorted({step,5000})]
            queue.save(folder/"selected-by-loss.json",dict(candidates=rows))
        def launch(cmd,**kwargs):
            if "training/size_train.py" not in str(cmd[2]):
                return
            folder=Path(cmd[cmd.index("--output")+1])
            steps=int(cmd[cmd.index("--steps")+1])
            feedback=[Path(cmd[i+1]).name for i, arg in enumerate(cmd) if arg=='--feedback']
            calls.append(dict(job=folder.name,steps=steps,save_every=int(cmd[cmd.index("--save-every")+1]),feedback=feedback))
            receipt=folder/"checkpoints"/f"global_step_{steps}"/"size_complete.json"
            queue.save(receipt,{"step":steps})
        def selected(folder):
            return folder/"checkpoints"/("global_step_4500" if folder.name=="prompt-task-8" else "global_step_10000")
        with (patch.object(queue,"OUT",root),patch.object(queue,"STATE",root/"state"),
              patch.object(queue,"both"),patch.object(queue,"feedback"),
              patch.object(queue,"evaluate",return_value={"success":4}),
              patch.object(queue,"select_by_loss",side_effect=selected),
              patch.object(queue.subprocess,"run",side_effect=launch)):
            queue.run()
    tasks=['action-expert-raw',*(f'prompt-task-{n}' for n in (8,16,32))]
    guides=['action-expert-guide',*(f'prompt-guide-{n}' for n in (8,16,32))]
    assert [r['job'] for r in calls]==tasks+guides
    sources=['base','single-task-action-expert-5000',*tasks[1:],'single-task-action-expert-10000',
             'prompt-task-16-through-10000','prompt-task-32-through-10000']
    assert all(not r['feedback'] for r in calls[:4])
    assert all(r['feedback']==sources for r in calls[4:])
    assert all(r["steps"]==10000 and r["save_every"]==(100 if r["job"].startswith("prompt-") else 500)
               for r in calls)
    print(json.dumps(calls))


if __name__=="__main__":
    main()
