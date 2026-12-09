"""Archive only already-materialized training views and recorded feedback, without advancing the pipeline."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZIP_STORED, ZIP_DEFLATED, ZipFile

from modelscope_archive import B, OWNER, RELEASE, digest, place, upload_verify, write
from publish_size_subtasks import portable_parquet, VIEW_COLUMNS

OUT=Path("/data2/chenyiteng/results/size-ranking-1207")
NAME="RoboTwin-Blocks-Ranking-Size-Pools-261209"
STAGE=RELEASE/NAME
REPO=f"{OWNER}/{NAME}"
OFFICIAL=RELEASE/"blocks-ranking-size-subtasks-v1"
sys.path.insert(0,str(B/"training"))

def read(path):
    return json.loads(path.read_bytes())

def lines(path):
    return [json.loads(s) for s in path.read_bytes().splitlines() if s.strip()]

def sources():
    from size_pools import build_manifest
    base=build_manifest(OUT/"marked")
    rows={p:{r["scene"]:r for r in base[p]} for p in base}
    for file in sorted((OUT/"feedback/cases").glob("*/feedback.json")):
        receipt=read(file)
        if receipt["status"] not in ("natural_success","recovered"):
            continue
        for pool,row in receipt.get("pools",{}).items():
            if pool=="recovery" and (receipt["status"]!="recovered" or row.get("native_success") is not True):
                raise ValueError(f"Missing native success receipt for {row['scene']}")
            prior=rows[pool].setdefault(row["scene"],row)
            if Path(prior["root"]).resolve()!=Path(row["root"]).resolve():
                raise ValueError(f"Conflicting materialization for {row['scene']}")
    return rows

def portable_metadata(value):
    if isinstance(value,dict):
        return {k:portable_metadata(v) for k,v in value.items() if not k.startswith("observation.images.")}
    if isinstance(value,list):
        return [portable_metadata(v) for v in value]
    if isinstance(value,str) and value.startswith(("/data/","/data2/","/home/")):
        return Path(value).name
    return value

def encode(value):
    return (json.dumps(value,ensure_ascii=False,separators=(",",":"))+"\n").encode()

def archive_episode(pool,row,seeds):
    import pyarrow.parquet as pq
    scene=row["scene"]
    root=Path(row["root"])
    official=scene.startswith("official-")
    number=int(scene.split("-")[-1]) if official else 0
    name=f"episode_{number:06d}"
    episode=lines(root/"meta/episodes.jsonl")[number]
    n=episode["length"]
    relative=Path(pool)/f"{scene}.zip"
    final=STAGE/relative
    final.parent.mkdir(parents=True,exist_ok=True)
    spans=[list(map(int,span)) for span in row["spans"]]
    if not spans or any(not 0<=a<b<=n for a,b in spans):
        raise ValueError(f"Invalid spans in {scene}")
    origin=row.get("origin")
    prefix=row.get("prefix_frames")
    if pool=="recovery" and not origin:
        meta=read(root.parent/"source_manifest.json")["lineage"][0]
        if meta["successful"] is not True:
            raise ValueError(f"Unsuccessful source {scene}")
        prefix=next(s["start_frame"] for s in meta["recorded_phase_spans"] if s["phase"]=="teacher")
    record=dict(pool=pool,scene=scene,seed=seeds[number] if official else int(scene.split("-")[1]),
        source_episode=number,frames=n,spans=spans,archive=relative.as_posix(),
        source="official_clean" if official else "evaluated_policy" if origin else "prior_collection",
        prefix_frames=prefix,frame_zero="teacher_intervention" if origin and pool=="recovery" else "episode_start")
    prefix_data=None
    if origin and pool=="recovery":
        from size_recovery_timeline import load_prefix
        prefix_data=load_prefix(origin,root.parents[1],prefix,n)
        record["timeline"]=prefix_data[0]
    if final.is_file():
        with ZipFile(final) as z:
            existing=read_member(z,"record.json")
        if existing==record:return record
        if prefix_data is None or existing!={k:v for k,v in record.items() if k!="timeline"}:
            raise ValueError(f"Changed snapshot {scene}")
    with tempfile.TemporaryDirectory(dir=STAGE.parent) as tmp:
        rel=Path("data/chunk-000")/(name+".parquet")
        if official:
            parquet=OFFICIAL/"marked"/rel
        else:
            parquet=Path(tmp)/"portable.parquet"
            portable_parquet(root/rel,parquet,root)
        info=pq.ParquetFile(parquet)
        if info.metadata.num_rows!=n or not set(VIEW_COLUMNS).issubset(info.schema_arrow.names):
            raise ValueError(f"Invalid parquet in {scene}")
        per_frame=root/"labels"/(name+".jsonl")
        if not per_frame.is_file():per_frame=root/"samples.jsonl"
        annotations=lines(per_frame)
        if len(annotations)!=n:raise ValueError(f"Missing frame labels for {scene}")
        temp=final.with_suffix(".partial")
        with ZipFile(temp,"w",compression=ZIP_STORED,allowZip64=True) as z:
            z.write(parquet,"episode.parquet")
            z.writestr("record.json",encode(record))
            z.writestr("labels.jsonl",b"".join(encode(portable_metadata(i)) for i in annotations),compress_type=ZIP_DEFLATED)
            z.writestr("meta/episode.json",encode(portable_metadata(episode)))
            for file in ["tasks.jsonl","info.json"]:
                z.write(root/"meta"/file,"meta/"+file,compress_type=ZIP_DEFLATED)
            for src,dest in [(root/"annotations"/(name+".json"),"stages.json"),(root/"episode.json","source_episode.json")]:
                if src.is_file():z.writestr(dest,encode(portable_metadata(read(src))),compress_type=ZIP_DEFLATED)
            geometry=root/"geometry"/(name+".npz")
            if geometry.is_file():z.write(geometry,"geometry.npz")
            if prefix_data is not None:
                from size_recovery_timeline import write_prefix
                native=root.parent.parent/"native-success.json"
                verify=read(native)
                if verify["native_success"] is not True:raise ValueError(f"Native failure: {scene}")
                z.writestr("native-success.json",encode(portable_metadata(verify)),compress_type=ZIP_DEFLATED)
                # These are the policy observations already saved before intervention, at their native cadence.
                for obs in sorted(Path(origin).glob("input-*.npz")):
                    if int(obs.stem[6:])<prefix:z.write(obs,"recorded-prefix/"+obs.name)
                write_prefix(z,origin,prefix_data)
        temp.replace(final)
    return record

def read_member(z,name):
    return json.loads(z.read(name))

def prepare():
    STAGE.mkdir(parents=True,exist_ok=True)
    pools=sources()
    seeds=[int(x) for x in (OFFICIAL/"official-seeds.txt").read_text().split()]
    records=[]
    from concurrent.futures import ThreadPoolExecutor
    items=[(kind,row,seeds) for kind in ("marked","recovery") for row in pools[kind].values()]
    with ThreadPoolExecutor(max_workers=2) as writer:
        for record in writer.map(lambda args:archive_episode(*args),items):
            records.append(record)
    (STAGE/"manifest.jsonl").write_bytes(b"".join(encode(r) for r in records))
    summary=dict(task="blocks_ranking_size",snapshot="261209",materialized={k:len(v) for k,v in pools.items()},
                 exported={k:sum(x['pool']==k for x in records) for k in ("marked","recovery")},
                 frames={k:sum(x['frames'] for x in records if x['pool']==k) for k in ("marked","recovery")},
                 eligible={k:sum(b-a for x in records if x['pool']==k for a,b in x['spans']) for k in ("marked","recovery")})
    recovered=[r for r in records if r["pool"]=="recovery"]
    feedback=[r["timeline"] for r in recovered if "timeline" in r]
    summary["recovery_timeline"]=dict(total_actions=sum(r.get("timeline",{}).get("total_steps",r["frames"]) for r in recovered),
        added_policy_actions=sum(r["policy_steps"] for r in feedback),
        policy_three_view_steps=sum(len(r["policy_three_view_steps"]) for r in feedback),
        policy_observer_captures=sum(len(r["policy_observer_steps"]) for r in feedback),
        incomplete_three_view_prefixes=sum(len(r["policy_three_view_steps"])<r["policy_steps"] for r in feedback))
    write(STAGE/"summary.json",summary)
    place(B/"data/read_size_pool_snapshot.py",STAGE/"read_size_pool_snapshot.py")
    place(RELEASE/"modelscope-expert-v011/LICENSE",STAGE/"LICENSE")
    card=(B/"ops/SIZE_POOL_SNAPSHOT_CARD.md").read_text().replace("MARKED_COUNT",str(summary['exported']['marked'])).replace("RECOVERY_COUNT",str(summary['exported']['recovery']))
    (STAGE/"README.md").write_text(card)
    sys.path.insert(0,str(B/"data"))
    from read_size_pool_snapshot import read_frame
    examples=[next(x for x in records if x["pool"]==p and x["source"]==s) for p,s in
              (("marked","official_clean"),("marked","prior_collection"),("marked","evaluated_policy"),("recovery","prior_collection"),("recovery","evaluated_policy"))]
    for r in examples:
        sample=read_frame(STAGE,r["pool"],r["scene"],r["spans"][0][0])
        if not (sample["eligible"] and len(sample["images"])==3 and len(sample["record"]["action"])==14):
            raise ValueError(f"Reader verification failed for {r['scene']}")
    files=sorted(p for p in STAGE.rglob("*") if p.is_file() and p.name!="SHA256SUMS")
    (STAGE/"SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(STAGE).as_posix()}\n" for p in files))
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("prepare","publish"));args=p.parse_args()
    if args.action=="prepare":prepare()
    else:
        if not (STAGE/"SHA256SUMS").is_file():raise ValueError("Snapshot still assembling")
        receipt=upload_verify(STAGE,REPO,"dataset","MIT","Archive existing marked and successful recovery pools, 261209","summary.json")
        write(B/"results/size-pools-261209-modelscope.json",dict(**receipt,**read(STAGE/"summary.json")))
        print(json.dumps(receipt),flush=True)
