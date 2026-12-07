"""Exercise the production binary HTTP client on recorded RGB-D."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"inference"))
from size_sam_client import SizeSAMClient

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("url")
    ap.add_argument("case",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    c=SizeSAMClient(args.url)
    with np.load(args.case/"camera.npz") as f:
        K,E=f["K"],f["E"]
    tag="rpc-probe-"+args.case.name
    c.reset(tag)
    rows=[]
    try:
        for t in range(0,201,25):
            with np.load(args.case/f"frame-{t:04d}.npz") as f:
                rgb,depth=f["rgb"],f["depth"]
            start=perf_counter()
            blocks=c.observe(tag,rgb,depth,K,E)
            rows.append({"step":t,"rpc_ms":round(1000*(perf_counter()-start),1),"blocks":blocks})
    finally:
        c.reset(tag)
    args.out.write_text(json.dumps(rows,indent=2))
    print("p50",np.median([r["rpc_ms"] for r in rows]),"first",rows[0]["rpc_ms"],"visible-first",sum(v["visible"] for v in rows[0]["blocks"].values()))
