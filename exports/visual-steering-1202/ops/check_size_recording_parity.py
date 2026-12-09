"""Compare dense recording and policy-only recording on identical native rollouts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def replay(source, dest, dense):
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import size_eval_episode as runner
    original = json.loads((source/"initial.json").read_bytes())
    class RecordedPolicy:
        def __init__(self, rpc):
            self.call = 0
        def validate_contract(self):
            pass
        def predict(self, packed):
            with np.load(source/f"input-{50*self.call:04}.npz") as saved:
                actions = saved["actions"]
            self.call += 1
            return dict(action=actions,request=packed["_collection_request"],batch_id=self.call)
    opts = SimpleNamespace(output=dest,condition="A",checkpoint=original["checkpoint"],
                           policy_endpoint="http://127.0.0.1:1",collect_action_images=dense)
    with patch.object(runner, "Pi05VLAClient", RecordedPolicy):
        episode=runner.Episode(opts,original["seed"])
        try:
            episode.goal=original["goal"]
            episode.env.set_task_language(episode.goal)
            episode.run()
        finally:
            episode.env.offload(clear_cache=True)


def compare(a,b):
    import numpy as np
    inputs=sorted(p.name for p in a.glob("input-*.npz"))
    assert inputs and inputs==sorted(p.name for p in b.glob("input-*.npz"))
    exact={}
    for name in [*inputs,"scorer.npz"]:
        with np.load(a/name) as left, np.load(b/name) as right:
            for key in left.files:
                exact[key]=exact.get(key,True) and np.array_equal(left[key],right[key])
    chunks=lambda p:[(r["start"],r["end"],r["noise_seed"],r["instruction"]) for r in map(json.loads,(p/"chunks.jsonl").read_text().splitlines())]
    results=[json.loads((d/"result.json").read_bytes()) for d in (a,b)]
    return dict(seed=results[0]["seed"],calls=len(inputs),exact={k:bool(v) for k,v in exact.items()},
                matching_call_schedule=chunks(a)==chunks(b),steps=[r["steps"] for r in results],
                success=[r["native_success"] for r in results],seconds=[round(r["seconds"],2) for r in results])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--mode",choices=["pair","dense","fast"],default="pair")
    parser.add_argument("--gpu",type=int,choices=[5,6],default=5)
    args=parser.parse_args()
    if args.mode!="pair":
        replay(args.source,args.output,args.mode=="dense")
        return
    from size_runtime import AP, B, environment
    args.output.mkdir(parents=True,exist_ok=True)
    runs=[(p.parent,json.loads(p.read_bytes())) for p in args.source.glob("seed-*/result.json")]
    selected=[min((r for r in runs if r[1]["native_success"]==v),key=lambda r:(r[1]["steps"],r[1]["seed"])) for v in (True,False)]
    rows=[]
    for source, meta in selected:
        for mode in ("dense","fast"):
            dest=args.output/mode
            cmd=[AP,"-uB",__file__,"--source",str(source),"--output",str(dest),"--mode",mode]
            subprocess.run(cmd,cwd=B/"rpent",env=environment(args.gpu),check=True)
        rows.append(compare(args.output/"dense"/source.name,args.output/"fast"/source.name))
        (args.output/"comparison.json").write_text(json.dumps(rows,indent=2))
        row=rows[-1]
        if not all(row["exact"].values()) or not row["matching_call_schedule"] or len(set(row["steps"]))>1 or row["success"]!=[meta["native_success"]]*2:
            raise RuntimeError(f"Recording parity failed for {source.name}")


if __name__=="__main__":
    main()
