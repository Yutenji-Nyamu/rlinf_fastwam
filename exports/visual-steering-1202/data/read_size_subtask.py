"""Read one cropped action window from either exact training view. Episode and frame are zero-based."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

CAMERAS=("observation.images.cam_high","observation.images.cam_left_wrist","observation.images.cam_right_wrist")


def read_window(root, episode, name, offset=0, view="raw", horizon=50):
    root=Path(root)
    if view not in ("raw","marked") or horizon<1:raise ValueError("Invalid view or horizon")
    segment=next(r for r in map(json.loads,(root/"segments.jsonl").read_text().splitlines()) if r["episode"]==episode and r["object"]==name)
    frame=segment["start"]+offset
    if not segment["start"]<=frame<segment["stop"]:raise IndexError("Frame is outside this object segment")
    table=pq.ParquetFile(root/segment[view]).read().slice(frame,min(horizon,segment["stop"]-frame))
    images={k:np.array(Image.open(io.BytesIO(table[k][0].as_py()["bytes"])).convert("RGB")) for k in CAMERAS}
    ids={r["task_index"]:r["task"] for r in map(json.loads,(root/view/"meta/tasks.jsonl").read_text().splitlines())}
    return dict(episode=episode,seed=segment["seed"],object=name,frame=frame,images=images,
                instruction=ids[table["task_index"][0].as_py()],state=np.asarray(table["observation.state"][0].as_py()),
                actions=np.asarray(table["action"].to_pylist()),stop=segment["stop"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("."));ap.add_argument("--episode",type=int,default=0)
    ap.add_argument("--object",choices=("small","middle","large"),default="middle")
    ap.add_argument("--view",choices=("raw","marked"),default="marked");ap.add_argument("--offset",type=int,default=0)
    a=ap.parse_args();sample=read_window(a.root,a.episode,a.object,a.offset,a.view)
    print(sample["instruction"],"frame",sample["frame"],"state",sample["state"].shape,"actions",sample["actions"].shape)
    print({k:v.shape for k,v in sample["images"].items()})
