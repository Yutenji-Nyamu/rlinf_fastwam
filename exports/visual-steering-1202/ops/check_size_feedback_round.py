"""Regression on genuine routes, matched views and a simulated unavailable optional reviewer."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from size_dev_recovery import read, recover_one, save
from size_feedback_round import index_round
from size_runtime import OUT


def check_outage():
    with tempfile.TemporaryDirectory() as t:
        base=Path(t)
        calls=[]
        def invoke(cmd,**unused):
            mode=cmd[cmd.index("--worker")+1]
            case=Path(cmd[-1])
            calls.append(mode)
            if mode=="native":
                save(case/"case-review.json",dict(stage=dict(stage="place_actor",arm="left",block="middle"),contacts={}))
                raise subprocess.CalledProcessError(1,cmd)
            if mode=="case":
                raise subprocess.TimeoutExpired(cmd,95)
        for seed in (1,2):
            scene=base/f"source-{seed}"
            save(scene/"result.json",dict(seed=seed))
            with patch("size_runtime.environment",return_value={}),patch("subprocess.run",side_effect=invoke):
                result=recover_one(scene,base/"queue"/f"case-{seed}",{"prefix":5},5)
            assert result["status"]=="diagnosis_deferred"
        assert calls==["native","case","native"]
        return dict(native_attempts=2,remote_calls=1,deferred_reviews=2)


def check_views():
    case=OUT/"feedback-acceptance/seed-380078"
    views=read(case/"accepted-views.json")
    frames=int(read(case/"observations.replay.json")["frames"])
    ls={}
    for k in ("raw","marked"):
        root=Path(views[k]["root"])
        ls[k]=pq.read_table(next((root/"data").rglob("*.parquet")))
    assert all(t.num_rows==frames for t in ls.values())
    for k in ("observation.state","action","observation.images.cam_left_wrist","observation.images.cam_right_wrist"):
        assert ls["raw"][k].equals(ls["marked"][k])
    frame=views["marked"]["spans"][0][0]
    head=lambda k: np.asarray(Image.open(BytesIO(ls[k]["observation.images.cam_high"][frame].as_py()["bytes"])))
    diff=int(np.count_nonzero(np.any(head("raw")!=head("marked"),axis=2)))
    assert diff>0
    return dict(seed=380078,raw_frames=frames,marked_file_frames=frames,
                marked_supervision_frames=sum(b-a for a,b in views["marked"]["spans"]),
                compared_head_frame=frame,changed_pixels=diff,wrists_state_action_equal=True)


if __name__=="__main__":
    # Archived real rollouts exercise routing, independently of the fresh 96-scene benchmark.
    bank=read(OUT/"seeds-formal-original128.json")["seeds"][:96]
    old=OUT/"evaluation/base/formal"
    routes=index_round(old,bank,["A"])
    failures=[r for r in routes if not r["success"]]
    assert len(routes)==96 and all(r["entry"] and r["entry"]["prefix"]>=0 for r in failures)
    result=dict(archive_only=True,total_archived_cases=len(routes),native_success_routes=len(routes)-len(failures),
                attached_teacher_entries=len(failures),views=check_views(),outage=check_outage())
    save(OUT/"feedback-acceptance/verified.json",result)
    print(json.dumps(result))
