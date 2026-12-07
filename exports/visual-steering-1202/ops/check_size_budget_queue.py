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
            calls.append(dict(job=folder.name,steps=steps,save_every=int(cmd[cmd.index("--save-every")+1])))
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
    assert len(calls)==8 and len({r["job"] for r in calls})==8
    assert all(r["steps"]==5000 and r["save_every"]==(100 if r["job"].startswith("prompt-") else 500)
               for r in calls)
    print(json.dumps(calls))


if __name__=="__main__":
    main()
