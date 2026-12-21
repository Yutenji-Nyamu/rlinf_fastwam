"""Match official and online targets by seed on the shared development scenes."""
from pathlib import Path
import json
import sys

import numpy as np
import pyarrow.parquet as pq


def read(p):
    return json.loads(p.read_bytes())


def compare(g, demos, links, labels):
    folder=g/"guided-selection"
    runs=[folder/"rollouts"/s["label"]/"formal/A" for s in read(folder/"candidates.json") if s["step"]==44000]
    rows=[]
    for demo, event in zip(links,labels):
        i=demo["episode"]
        assert i==event["episode"]
        if not demo["shared"]:
            continue
        seed=demo["scene"]
        src=demos/f"data/chunk-000/episode_{i:06d}.parquet"
        act=np.asarray(pq.read_table(src,columns=["action"],use_threads=False)["action"].to_pylist())
        f=runs[4]/f"seed-{seed}"
        goals={j["role"]:(c["start"]+j["slot"],j["values"]) for row in (f/"chunks.jsonl").read_bytes().splitlines()
               for c in [json.loads(row)] for j in c["gar"]["goals"] if c["start"]<200}
        with np.load(runs[0]/f"seed-{seed}/input-0000.npz",allow_pickle=False) as pred:
            u=pred["actions"][:,5]
        steps=event["spans"]
        def distance(role,idx):
            tick=steps[role][1]
            clock,values=goals[role]
            return [tick,clock,*np.round(np.rad2deg(act[tick-1,idx:idx+6]-values),3).tolist()]
        rows.append(dict(seed=seed,episode=i,pick=distance("pick",0),approach=distance("approach",0),
                         align=distance("align",7),pull=distance("pull",7),
                         wrist_deg=np.round(np.rad2deg([act[steps["pick"][1]-1,5],u[48],goals["pick"][1][5]]),3).tolist(),
                         success=[bool(read(p/f"seed-{seed}"/"result.json")["native_success"]) for p in runs]))
    assert len(rows)==34
    return dict(columns="expert_step, online_step, joint 1-6 expert minus online command in degrees",
                wrist_order=["expert","no_guidance_at_49","online_function"],rows=rows)


if __name__=="__main__":
    g=Path(sys.argv[1])
    path=Path(next(x["canonical_root"] for x in read(Path(sys.argv[2]))['sources'] if x["name"]=='put_object_cabinet'))
    directory=Path(__file__).parent
    print(json.dumps(compare(g,path,read(directory/"guide111.json")["episodes"],read(directory/"label114.json")["events"])))
