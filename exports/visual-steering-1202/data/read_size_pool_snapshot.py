"""Read one archived RoboTwin sorting frame, its three cameras, and existing supervision."""
import json
from io import BytesIO
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

def _manifest_record(folder, pool, scene):
    with (Path(folder)/"manifest.jsonl").open(encoding="utf-8") as stream:
        return next(r for r in map(json.loads, stream) if r["pool"]==pool and r["scene"]==scene)

def _images(row):
    from PIL import Image
    out={}
    for col in list(row):
        if col.startswith("observation.images."):
            out[col.rsplit(".",1)[1]]=Image.open(BytesIO(row.pop(col)["bytes"])).convert("RGB")
    return out

def read_frame(folder, pool, scene, frame):
    import pyarrow.parquet as pq
    folder=Path(folder)
    record=_manifest_record(folder,pool,scene)
    if not 0<=frame<record["frames"]:
        raise IndexError(frame)
    with ZipFile(folder/record["archive"]) as archive:
        with archive.open("episode.parquet") as stream:
            parquet=pq.ParquetFile(stream)
            start=0
            for group in range(parquet.num_row_groups):
                length=parquet.metadata.row_group(group).num_rows
                if frame<start+length:
                    row=parquet.read_row_group(group).slice(frame-start,1).to_pylist()[0]
                    break
                start+=length
        views=_images(row)
        with archive.open("labels.jsonl") as labels:
            annotation=next(json.loads(line) for index,line in enumerate(labels) if index==frame)
    return dict(images=views,record=row,label=annotation,eligible=any(a<=frame<b for a,b in record["spans"]))


def iter_recovery_steps(folder, scene, start=0, stop=None):
    """Read [start, stop) on the episode clock. Images only appear where this run recorded them."""
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    record=_manifest_record(folder,"recovery",scene)
    later=record["frame_zero"]=="teacher_intervention"
    info=record.get("timeline")
    if later and (not info or info["schema"]!="recovery-timeline-v2"):
        raise ValueError("Download the updated manifest and recovery ZIP for full-episode access")
    prefix=record["prefix_frames"]
    offset=prefix if later else 0
    total=record["frames"]+offset
    stop=total if stop is None else stop
    if not 0<=start<=stop<=total:
        raise IndexError((start,stop,total))
    with ZipFile(Path(folder)/record["archive"]) as z:
        if later and start<min(prefix,stop):
            with np.load(BytesIO(z.read("timeline/policy.npz")),allow_pickle=False) as data:
                states,actions=data["state"],data["action"]
            observers=set(info["policy_observer_steps"])
            for c in json.loads(z.read("timeline/chunks.json")):
                for t in range(max(start,c["start"]),min(stop,c["end"])):
                    images,model_head,depth={},None,None
                    if t==c["start"]:
                        with np.load(BytesIO(z.read(f"recorded-prefix/input-{t:04d}.npz")),allow_pickle=False) as data:
                            for name,pixels in zip(("cam_high","cam_left_wrist","cam_right_wrist"),
                                                   (data["head"],*data["wrists"]),strict=True):
                                images[name]=Image.fromarray(pixels)
                            model_head=Image.fromarray(data["model_head"])
                    if t in observers:
                        with np.load(BytesIO(z.read(f"recorded-prefix/observer-{t:04d}.npz")),allow_pickle=False) as obs:
                            if "cam_high" not in images:
                                images["cam_high"]=Image.fromarray(obs["rgb"])
                            depth=obs["depth"]
                    yield dict(step=t,phase="policy",images=images,has_three_views=len(images)==3,
                               model_head=model_head,observer_depth=depth,
                               record={"observation.state":states[t].tolist(),"action":actions[t].tolist()},
                               label=None,instruction=c["instruction"],guidance=c["guidance"],eligible=False)
        first=max(start,offset)-offset
        end=stop-offset
        if end<=first:
            return
        with z.open("episode.parquet") as stream,z.open("labels.jsonl") as labels:
            parquet=pq.ParquetFile(stream)
            annotations=islice(labels,first,end)
            pos=0
            for batch in parquet.iter_batches(batch_size=24):
                lo,hi=max(pos,first),min(pos+len(batch),end)
                if lo<hi:
                    for index,row in enumerate(batch.slice(lo-pos,hi-lo).to_pylist(),lo):
                        images=_images(row)
                        label=json.loads(next(annotations))
                        phase="policy" if index+offset<prefix else "teacher"
                        yield dict(step=index+offset,phase=phase,images=images,has_three_views=len(images)==3,
                                   model_head=None,observer_depth=None,record=row,label=label,
                                   instruction=label.get("instruction"),guidance=label.get("guidance"),
                                   eligible=any(a<=index<b for a,b in record["spans"]))
                pos+=len(batch)
                if pos>=end:break

def read_recovery_step(folder,scene,step):
    return next(iter_recovery_steps(folder,scene,step,step+1))
