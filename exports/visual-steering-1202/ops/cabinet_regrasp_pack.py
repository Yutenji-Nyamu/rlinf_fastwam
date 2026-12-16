"""Native recovery stream -> one LeRobot source plus nonduplicated supervision spans."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from cabinet_regrasp_teacher import WORK, CANDIDATES, read, save, B
sys.path[:0]=[str(B/'data'),str(B/'training'),str(B/'inference')]
from build_visual_pair import ImageStats, encoded_png, numeric_stats, write_jsonl
from cabinet_regrasp_slots import LIFT
from cabinet_slots import OPEN_TRAVEL_M
from size_pools import PoolWindows

CAM={"head":"observation.images.cam_high","left_wrist":"observation.images.cam_left_wrist",
     "right_wrist":"observation.images.cam_right_wrist"}


def chosen(seed):
    folder=WORK/f"seed-{seed}"
    return folder/read(folder/"chosen.json")["directory"]


def convert(args):
    seed,ep,offset,raw,out,folder=args
    trace=read(folder/"success.json")
    prefix,n=trace["prefix"],trace["stop"]
    assert trace["seed"]==seed and trace["native_success"] and trace["max_state_error"]<1e-5
    stages={a["stage"]:a for a in trace["stages"]}
    lift=stages["lift"]
    assert stages["regrasp"]["bits"]==lift["bits"]==3 and lift["travel"]>=OPEN_TRAVEL_M
    assert prefix<lift["stop"]==trace["recover_stop"]<n<=700
    files=folder/"native_steps"
    metadata=[json.loads(line) for key in ("prefix_replay","teacher")
              for line in (files/key/"steps.jsonl").read_bytes().splitlines()]
    assert len(metadata)==n and metadata[-1]["episode_status"]["eval_success"]
    schema=pq.read_schema(raw/"data/chunk-000/episode_000000.parquet")
    data={k:[] for k in schema.names}
    get_stats={k:ImageStats() for k in CAM.values()}
    state,action,xyz=[],[],[]
    prev=None
    digest=hashlib.sha256()
    for i,item in enumerate(metadata):
        phase="prefix_replay" if i<prefix else "teacher"
        assert item["phase"]==phase and item["before_action_count"]==i and item["seed"]==seed
        assert item["instruction"]==trace["goal"] and item["episode_status"]["take_action_cnt"]==i+1
        with np.load(files/phase/f"step-{i:06d}.npz") as f:
            s,a=f["qpos_target14"],f["action14"]
            assert prev is None or np.array_equal(prev,s)
            prev=f["after_qpos_target14"]
            if i<prefix:digest.update(a.tobytes())
            else:assert np.array_equal(prev,a)
            state.append(s)
            action.append(a)
            xyz.append(json.loads(f["scene_points_json"].tobytes())["object"]["pose_wxyz"][:3])
            for src,key in CAM.items():
                rgb=f[src]
                assert rgb.shape==(240,320,3) and rgb.dtype==np.uint8
                data[key].append(encoded_png(rgb))
                get_stats[key].add(rgb)
    assert digest.hexdigest()==trace["action_sha256"]
    xyz=np.asarray(xyz)
    assert np.max(np.abs(xyz[prefix]-trace['handoff'][0]))<1e-5
    z0=xyz[stages["regrasp"]["stop"],2]
    stop=lift["start"]+int(np.flatnonzero(xyz[lift["start"]:lift["stop"]+1,2]-z0>=LIFT)[0])
    spans=[[prefix,stop]]
    data.update({"observation.state":np.asarray(state,np.float32),"action":np.asarray(action,np.float32),
                 "timestamp":np.arange(n,dtype=np.float32)/50,"frame_index":np.arange(n),
                 "episode_index":np.full(n,ep),"task_index":np.full(n,ep),"index":np.arange(offset,offset+n)})
    stats={k:v.result() for k,v in get_stats.items()}
    for name,arr in data.items():
        if name in stats:continue
        assert np.isfinite(arr).all()
        stats[name]={k:v if k=="count" else np.asarray(v).flatten().tolist() for k,v in numeric_stats(arr).items()}
        data[name]=arr.tolist()
    tab=pa.Table.from_pydict(data,schema=schema)
    dest=out/f"data/chunk-000/episode_{ep:06d}.parquet"
    dest.parent.mkdir(parents=True,exist_ok=True)
    pq.write_table(tab,dest)
    assert pq.read_table(dest,columns=["action","observation.state"]).equals(tab.select(["action","observation.state"]))
    label=dict(seed=seed,object=trace["object"],source=folder.name,trigger=trace["trigger"],
               prefix=prefix,spans=spans,stop=n,lift_end=lift["stop"],drawer_m=trace["drawer_at_entry"],
               carried_m=round(float(xyz[lift['stop'],2]-z0),5),success=True,
               max_state_error=trace["max_state_error"],prefix_sha256=digest.hexdigest(),
               command=trace["goal"],options=trace["options"],stages=trace["stages"])
    save(out/f"annotations/episode_{ep:06d}.json",label)
    print(seed,n,spans,flush=True)
    return label,dict(episode_index=ep,stats=stats)


def pack(seeds,target,*,extra=(),prefix=None):
    assert (seeds or extra) and all(i in CANDIDATES for i in seeds)
    pool=read(WORK/"clean-pools.json")
    raw=Path(pool["raw"][0]["root"])
    info=read(raw/"meta/info.json")
    assert info["fps"]==50
    total=0
    pending=target.with_name(target.name+".building")
    assert not target.exists()
    args=[]
    paths=[chosen(seed) for seed in seeds]+list(extra)
    for ep,folder in enumerate(paths):
        trace=read(folder/"success.json")
        args.append((trace["seed"],ep,total,raw,pending,folder))
        total+=trace["stop"]
    with ProcessPoolExecutor(max_workers=min(4,len(args))) as poolcpu:
        rows=list(poolcpu.map(convert,args))
    info.update(total_episodes=len(rows),total_frames=total,total_tasks=len(rows),splits={"train":f"0:{len(rows)}"})
    for k in CAM.values():info["features"][k]["shape"]=[3,240,320]
    meta=pending/"meta"
    save(meta/"info.json",info)
    write_jsonl(meta/"episodes.jsonl",[dict(episode_index=i,tasks=[a["command"]],length=a["stop"])for i,(a,_) in enumerate(rows)])
    write_jsonl(meta/"tasks.jsonl",[dict(task_index=i,task=a["command"])for i,(a,_) in enumerate(rows)])
    write_jsonl(meta/"episodes_stats.jsonl",[r for _,r in rows])
    pool["recovery"]=[dict(root=str(target),scene=(f"{prefix}-{i}-{row['seed']}" if prefix else f"regrasp-{row['seed']}"),offset=args[i][2],spans=row["spans"])
                      for i,(row,_) in enumerate(rows)]
    for j in [0,500,29500]:
        sampler=PoolWindows(pool,{},123,j,j+3)
        tags=[]
        for ix in range(96):
            key,row,frame,valid=sampler.locate(ix)
            assert 1<=valid<=50 and any(b<=frame and frame+valid<=e for b,e in row["spans"])
            tags.append(key)
        assert [tags.count(k)for k in ("raw","critical","recovery")]==[16,32,48]
        assert set(tags[1::2])=={"recovery"}
    print("totals",{k:sum(e-b for r in v for b,e in r["spans"])for k,v in pool.items()},flush=True)
    pending.rename(target)
    if target.name=="recovery":
        save(target.parent/"manifest.json",pool)


if __name__=="__main__":
    if len(sys.argv)>1:
        pack([int(sys.argv[1])],WORK/("preview-"+sys.argv[1]))
    else:
        pack([k for k in CANDIDATES if (WORK/f"seed-{k}/chosen.json").exists()],WORK/"recovery")
