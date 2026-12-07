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
            return folder/"checkpoints"/"global_step_5000"
        with (patch.object(queue,"OUT",root),patch.object(queue,"STATE",root/"state"),
              patch.object(queue,"both"),patch.object(queue,"feedback"),
              patch.object(queue,"evaluate",return_value={"success":4}),
              patch.object(queue,"select_by_loss",side_effect=selected),
              patch.object(queue.subprocess,"run",side_effect=launch)):
            queue.run()
    tasks=['action-expert-raw',*(f'prompt-task-{n}' for n in (8,16,32))]
    guides=['action-expert-guide',*(f'prompt-guide-{n}' for n in (8,16,32))]
    assert [r['job'] for r in calls]==tasks+guides
    sources=['base','single-task-action-expert-5000',*tasks[1:]]
    assert all(not r['feedback'] for r in calls[:4])
    assert all(r['feedback']==sources for r in calls[4:])
    assert all(r["steps"]==5000 and r["save_every"]==(100 if r["job"].startswith("prompt-") else 500)
               for r in calls)
    print(json.dumps(calls))


if __name__=="__main__":
    main()
