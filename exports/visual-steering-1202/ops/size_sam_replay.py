"""Observe archived simulated RGB-D only. Independent pose labels are read by the scorer."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"inference"))
from size_block_vision import SizeBlockVision, make_predictor, world_from_depth

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("cases",nargs="+",type=Path)
    args=parser.parse_args()
    model=make_predictor(args.checkpoint, "cuda")
    with torch.inference_mode():
        for p in args.cases:
            tracker=SizeBlockVision(model)
            with np.load(p/"camera.npz") as c:
                K,E=c["K"],c["E"]
            rows=[]
            for f in sorted(p.glob("frame-*.npz")):
                with np.load(f) as src:
                    rgb,depth=src["rgb"],src["depth"]
                start=perf_counter()
                world=world_from_depth(depth,K,E)
                blocks=tracker.observe(rgb,world_xyz=world)
                rows.append(dict(step=int(f.stem.split("-")[1]),blocks=blocks,ms=round((perf_counter()-start)*1000,2)))
            tmp=p/"vision.jsonl.tmp"
            tmp.write_text("".join(json.dumps(r)+"\n" for r in rows))
            tmp.replace(p/"vision.jsonl")
            print(p.name,len(rows),sum(sum(v["visible"] for v in r["blocks"].values()) for r in rows),flush=True)

if __name__=="__main__":
    main()
