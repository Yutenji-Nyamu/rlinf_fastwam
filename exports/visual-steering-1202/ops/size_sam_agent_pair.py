"""One bounded online-planner model turn per image, predicting both click and box."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import monotonic

ROOT=Path("/data/chenyiteng/deployment-20261202/visual-steering56")
TASK=Path("/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-rollouts/blocks_ranking_size")


def one(inputs):
    seed, out, url = inputs
    os.environ.update(json.loads((ROOT/"inference-environment.json").read_text()))
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.chdir(ROOT/"rpent")
    sys.path[:0]=[str(ROOT/"inference"),str(ROOT/"rpent")]
    from model_budget import probe_config
    from rpent.planner.codex import run_probe_turn
    from size_sam_client import SizeSAMClient
    from PIL import Image
    import numpy as np
    path=TASK/f"seed-{seed}/policy/initial-head.png"
    with Image.open(path) as img:
        width,height=img.size
        rgb=np.array(img.convert("RGB"))
    cfg,selected=probe_config("online")
    prompt=f"Use this unmarked {width}x{height} pixel robot head-camera image. Select the largest cube to grasp. Return your direct grasp click [u,v] and a tight bounding box enclosing its visible outline [x0,y0,x1,y1] in this same image's pixel coordinates. Return both in this response."
    def vec(n):
        return {"type":"array","items":{"type":"integer"},"minItems":n,"maxItems":n}
    schema={"type":"object","properties":{"uv":vec(2),"box":vec(4)},"required":["uv","box"],"additionalProperties":False}
    started=monotonic()
    row={"seed":seed,"model":selected["model"],"effort":selected["effort"],"prompt":prompt}
    try:
        reply=json.loads(run_probe_turn(cfg,prompt=prompt,image_bytes=path.read_bytes(),
                            model=selected["model"],timeout_s=75,output_schema=schema))
        row["response"]=reply
        row["sam"]=SizeSAMClient(url).refine(rgb,reply["box"],reply["uv"])
    except Exception as exc:
        row["error"]=str(exc)[:300]
    row["elapsed_s"]=round(monotonic()-started,2)
    (out/f"{seed}.json").write_text(json.dumps(row))
    print(seed,"ok" if "sam" in row else type(row.get("error")).__name__,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--url",default="http://127.0.0.1:18966")
    ap.add_argument("--seeds",nargs="+",type=int,default=[100024,100027,100043,100044,100045,100047])
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(2) as workers:
        list(workers.map(one,[(s,args.out,args.url) for s in args.seeds]))
