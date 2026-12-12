"""Replay the three recorded controls through the production observation and switch code.
This measures simulator throughput and routing, not learned policy success.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,os,sys,time
import numpy as np
from cabinet_experiment import B,read,save

WORK=B/"size-ranking-1207/cabinet-priority"
def replay(mode):
    from size_eval_episode import Episode,Pi05VLAClient
    from size_cpu_planner import attach,STATS
    from size_solver_cache import enable
    enable()
    target=WORK/("speed-"+mode)
    bundle=target/"checkpoint"
    save(bundle/"size_slots.json",dict(scheduler="cabinet-v1-slot3"))
    Pi05VLAClient.validate_contract=lambda self:None
    batch=[]
    def setup(i):
        root=WORK/f"pilot-{i}"
        bank=read(root/"pilot.json")
        seed=bank["seeds"][0]
        args=SimpleNamespace(condition="A",seeds=[seed],checkpoint=str(bundle),output=target,
             policy_endpoint="http://127.0.0.1:1",instruction_manifest=root/"pilot.json",
             screened_reset=True,collect_action_images=False)
        ep=Episode(args,seed)
        seq=np.load(root/"actions.npy")
        def predict(x):
            req=x["_collection_request"]
            buf=seq[ep.step:ep.step+50]
            if not len(buf):raise RuntimeError(f"Did not reproduce expert at {seed}/{ep.step}")
            a=np.pad(buf,[(0,50-len(buf)),(0,0)],mode="edge")
            return dict(action=a,request=req,batch_id=f"{mode}-{seed}-{ep.step}")
        ep.policy.predict=predict
        return ep
    start=time.monotonic()
    for i in (0,24,49):batch.append(setup(i))
    setup_s=time.monotonic()-start
    start=time.monotonic()
    pool=attach(batch,3) if mode=="cpu" else None
    with ThreadPoolExecutor(len(batch))as thread:list(thread.map(lambda ep:ep.run(),batch))
    if pool:pool.shutdown()
    elapsed=time.monotonic()-start
    rows=[]
    for ep in batch:
        d=ep.out;v=read(d/"result.json")
        h=hashlib.sha256()
        for file in sorted(d.glob("*.npz")):
            with np.load(file) as data:
                for key in data.files:h.update(data[key].tobytes())
        for k in ("final.png","slot-events.json"):h.update((d/k).read_bytes())
        calls=[json.loads(l)for l in (d/"chunks.jsonl").read_text().splitlines()]
        for c in calls:
            del c["batch"]
            h.update(json.dumps(c,sort_keys=True).encode())
        rows.append(dict(seed=ep.seed,calls=len(calls),steps=v["steps"],success=v["native_success"],
                 events=ep.oracle_slots.events,signature=h.hexdigest()))
    result=dict(mode=mode,setup_s=setup_s,seconds=elapsed,rows=rows,planner=STATS)
    save(target/"trace.json",result)
    print("final",json.dumps(result),flush=True)
    os._exit(0)

if __name__=="__main__":replay(sys.argv[1])
