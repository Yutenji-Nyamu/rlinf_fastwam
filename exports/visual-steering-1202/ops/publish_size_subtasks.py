"""Package the exact 50 clean demonstrations and their reviewed object-level boundaries."""
from pathlib import Path
from collections import Counter
import json,shutil,sys,zipfile
from modelscope_archive import B,OWNER,RELEASE,place,digest,write,upload_verify

OUT=Path("/data2/chenyiteng/results/size-ranking-1207")
STAGE=RELEASE/"blocks-ranking-size-subtasks-v1"
REPO=f"{OWNER}/RoboTwin-Blocks-Ranking-Size-Subtasks"
VIEW_COLUMNS=("observation.images.cam_high","observation.images.cam_left_wrist","observation.images.cam_right_wrist")
GIT="https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202"
REV="9dc9299c163db059931898a9f0852098a61155a1"


def portable_parquet(source, dest, root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    table=pq.ParquetFile(source).read()
    changed=False
    for col in VIEW_COLUMNS:
        vals=table[col];missing=pc.struct_field(vals,"bytes").null_count
        if missing:
            images=vals.to_pylist()
            for item in images:
                if item["bytes"] is None:
                    item["bytes"]=(root/item["path"]).read_bytes();item["path"]=None
            table=table.set_column(table.schema.get_field_index(col),table.schema.field(col),pa.array(images,type=vals.type))
            changed=True
    if changed:
        dest.parent.mkdir(parents=True,exist_ok=True)
        partial=dest.with_suffix(".partial");pq.write_table(table,partial,compression="zstd");partial.replace(dest)
    else:
        place(source,dest)
    return table.select(["observation.state","action","frame_index"])


def prepare():
    STAGE.mkdir(parents=True,exist_ok=True)
    marked=OUT/"marked";src=next(s for s in json.loads((marked/"source_manifest.json").read_bytes())["sources"] if s["name"]=="blocks_ranking_size")
    raw=Path(src["canonical_root"]);full=json.loads((OUT/"size-official-subtasks.json").read_bytes())
    assert src["provenance"]["revision"]==REV
    with zipfile.ZipFile(src["native_archive"]) as archive:
        seedpath=next(k for k in archive.namelist() if k.endswith("/seed.txt"))
        seeds=list(map(int,archive.read(seedpath).split()))
        (STAGE/"official-seeds.txt").write_text(" ".join(map(str,seeds))+"\n")
    assert len(set(seeds))==50 and full["summary"]["internal_visual_boundaries"]==100
    # Keep both training views exact and make their image bytes readable with the network off.
    segments=[]
    for view,root in (("raw",raw),("marked",marked)):
        for f in sorted((root/"meta").glob("*")):
            if f.is_file():place(f,STAGE/view/"meta"/f.name)
    for folder in ("annotations","labels","geometry"):
        for f in sorted((marked/folder).iterdir()):
            if f.is_file():place(f,STAGE/"labels"/folder/f.name)
    for ep in full["episodes"]:
        n=ep["episode"]; rel=f"data/chunk-000/episode_{n:06}.parquet"
        rt=portable_parquet(raw/rel,STAGE/"raw"/rel,raw)
        mt=portable_parquet(marked/rel,STAGE/"marked"/rel,marked)
        if len(rt)!=ep["frames"] or not rt.equals(mt) or not ep["accepted"]:raise ValueError(f"Raw and marked episode mismatch: {n}")
        for part in ep["visual_spans"]:
            assert 0<=part["start"]<part["stop"]<=len(rt)
            segments.append(dict(episode=n,seed=seeds[n],raw="raw/"+rel,marked="marked/"+rel,**part))
    assert len(segments)==150
    (STAGE/"segments.jsonl").write_text("".join(json.dumps(r)+"\n" for r in segments))
    old=json.loads((OUT/"size-subtask-pools.json").read_bytes())
    for parts in old["objects"].values():
        for view,rows in parts.items():
            for row in rows:row["root"]=view
    write(STAGE/"subtask-pools.json",old)
    write(STAGE/"boundary-audit.json",dict(summary=full["summary"],episodes=full["episodes"]))
    tasks=[json.loads(x)["tasks"][0] for x in (raw/"meta/episodes.jsonl").read_text().splitlines()]
    formal=[json.loads(x.read_bytes()) for x in sorted((OUT/"evaluation96/base/formal/A").glob("seed-*/initial.json"))]
    eval_seeds=[x["seed"] for x in formal];assert len(eval_seeds)==96
    train_counts=dict(Counter(tasks));phrases=set(x["goal"] for x in formal)
    provenance=dict(task=src["name"],official="TianxingChen/RoboTwin2.0",revision=REV,archive=src["provenance"]["filename"],
                    archive_sha256=src["provenance"]["expected_lfs_sha256"],demonstrations=50,frames=sum(x["frames"] for x in full["episodes"]),segments=len(segments),
                    train_seeds=seeds,evaluation_seeds=eval_seeds,overlap=sorted(set(seeds)&set(eval_seeds)),
                    training_phrase_counts=train_counts,evaluation_phrases=sorted(phrases),evaluation_uses_phrase_in_training=phrases<=set(train_counts))
    write(STAGE/"provenance.json",provenance)
    place(RELEASE/"modelscope-expert-v011/LICENSE",STAGE/"LICENSE")
    place(B/"data/read_size_subtask.py",STAGE/"read_size_subtask.py")
    place(B/"ops/SIZE_SUBTASK_DATASET_CARD.md",STAGE/"README.md")
    import importlib.util
    spec=importlib.util.spec_from_file_location("reader",STAGE/"read_size_subtask.py")
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    for n,name in ((0,"small"),(31,"large"),(43,"small")):
        for view in ("raw","marked"):
            seg=next(r for r in segments if r["episode"]==n and r["object"]==name)
            sample=reader.read_window(STAGE,n,name,seg["stop"]-seg["start"]-1,view)
            assert sample["actions"].shape==(1,14) and len(sample["images"])==3
    paths=[f for f in sorted(STAGE.rglob("*")) if f.is_file() and f.name!="SHA256SUMS" and "__pycache__" not in f.parts]
    (STAGE/"SHA256SUMS").write_text("".join(digest(f)+"  "+f.relative_to(STAGE).as_posix()+"\n" for f in paths))
    write(B/"results/size-clean-seeds-language.json",provenance)
    print("ready",len(paths)+1,sum(p.stat().st_size for p in paths),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["publish"]:
        receipt=upload_verify(STAGE,REPO,"dataset","MIT","Publish 50 complete clean demonstrations and 150 reviewed object segments","segments.jsonl")
        write(B/"results/size-subtasks-modelscope.json",dict(**receipt,episodes=50,frames=23170,segments=150))
        print(receipt,flush=True)
    else:prepare()
