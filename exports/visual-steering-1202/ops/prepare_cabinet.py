"""Recompute aligned views using the same state machine and RPent renderer as evaluation."""
from pathlib import Path
import sys, json, io, copy, base64
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from modelscope_archive import B
sys.path[:0]=[str(B/x) for x in ("inference","data","training")]
from cabinet_slots import Drawer, cue, PHASES, PULL_HAND_M
from build_visual_pair import (HEAD, ImageStats, calibration_at, decode_image, encoded_png, numeric_stats,
                               replace_column, write_json, write_jsonl)
from robotwin50_native import load_native
import visual_guidance as renderer
from size_pools import raw_root, raw_manifest
from cabinet_experiment import read, TASK, LANG, DATA

WORK=B/"size-ranking-1207/cabinet-priority"
RAW=raw_root(TASK)
MARK=WORK/"aligned-v2"
SOURCE=next(r for r in read(DATA/"source_manifest.json")["sources"] if r["name"]==TASK)
ROWS=read(LANG)
STATS=[json.loads(l) for l in (RAW/"meta/episodes_stats.jsonl").read_bytes().splitlines()]

def encode(im,w):
    image=Image.fromarray(im)
    image.thumbnail((w,int(.75*w)))
    b=io.BytesIO()
    image.save(b,format="JPEG",quality=91,subsampling=0)
    return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()

def prepare(i):
    row=ROWS[i]
    name=f"episode_{i:06}"
    output=WORK/f"review-v2/{name}.json"
    reviewed=json.loads((WORK/f"marked/labels/{name}.jsonl").read_bytes().splitlines()[0])
    manual=next((p for p in reviewed["guidance"]["event_points"]
                 if p["kind"]=="source" and p["arm"]==row["params"]["{a}"]
                 and p.get("coordinate_source")=="reviewed_manipulated_part"),None)
    if output.exists() and read(output).get("reviewed_source")==bool(manual):return read(output)
    rel=f"data/chunk-000/{name}.parquet"
    table=pq.ParquetFile(RAW/rel).read()
    state=np.stack(table["observation.state"].to_pylist())
    action=np.stack(table["action"].to_pylist())
    native=load_native(SOURCE,i,state,action)
    idx=native["indices"]
    arm=row["params"]["{a}"]
    r=Drawer(arm,True)
    assert r.other==row["params"]["{b}"]
    g,h=(state[:,6 if a=="left" else 13] for a in (arm,r.other))
    u,v=(np.asarray(native["arms"][a]["tcp"])[idx,:3] for a in (arm,r.other))
    n=len(g)
    close,release=list(np.flatnonzero(np.diff(g<=.5)))[:2]
    close,release=int(close+1),int(release+1)
    handle=int(np.where(h<=.5)[0][0])
    pull=int(np.argmin(v[handle:,1]))+handle
    lift=close+int(np.where(u[close:,2]-u[close,2]>.01)[0][0])
    assert 0<close<handle<lift<release<n and v[handle,1]-v[pull,1]>=PULL_HAND_M
    # The ALOHA clean drawer slides along Y. The demonstrated right TCP is
    # 20.5 mm left of the bar midpoint. Use the same contact and pull as online.
    assert arm=="left" and abs(v[handle,1]-.0103)<.01 and abs(v[handle,2]-.8665)<.01
    bar=np.array([v[handle,0]+.0205,.0305341,.87463761])
    anchors=dict(object=u[close],handle=bar,pull=bar+[0.,-.16,0.],place=u[release])
    frames=[]; heads=[];texts=[];labels=[];stats=ImageStats()
    for j in range(n):
        r.advance(j,g[j],h[j],u[j],v[j],inside=j>=release)
        frames.append(r.active)
        rgb=decode_image(table[HEAD][j].as_py(),RAW)
        K=calibration_at(native["intrinsic"],int(idx[j]),(3,3))
        E=calibration_at(native["extrinsic"],int(idx[j]),(3,4))
        def project(x):
            if manual and x is anchors["object"]:
                return manual["uv"]
            uv=K @ (E @ np.r_[x,1.])
            assert uv[2]>0
            return uv[:2]/uv[2]
        text,points=cue(r,row["text"],anchors,project,rgb.shape,renderer)
        marked=renderer.render_guidance(rgb,points)
        assert bool(points["event_points"])==bool(np.any(marked!=rgb)),(i,j)
        texts.append(text)
        stats.add(marked)
        heads.append(encoded_png(marked))
        labels.append(dict(frame=j,phase=r.active,arm=arm,task=text,guidance=points))
    bounds=[frames.index(k) for k in PHASES]+[n]
    assert bounds[1]==close and handle<bounds[2]<=lift and np.all(np.diff(bounds)>0)
    parts=[dict(phase=k,start=b,stop=e) for k,b,e in zip(PHASES,bounds,bounds[1:])]
    assert all(frames[b["start"]:b["stop"]]==[b["phase"]]*(b["stop"]-b["start"]) for b in parts)
    # Task IDs are assigned after all distinct texts have been enumerated.
    table=replace_column(table,HEAD,heads)
    pq.write_table(table,MARK/rel)
    write_jsonl(MARK/f"labels/{name}.jsonl",labels)
    ix=[0,close,handle,bounds[2],release-3,n-1]
    shots=[dict(t=j,src=encode(decode_image(heads[j],RAW),400),phase=frames[j]) for j in ix]
    record=dict(episode=i,seed=row["seed"],frames=n,object=row["params"]["{A}"],arm=arm,handle=handle,lift=lift,
                reviewed_source=bool(manual),
                release=release,segments=parts,events=r.events,travel=round(float(v[handle,1]-v[pull,1]),5),
                edge=sum(bool(e.get('outside_image')) for l in labels for e in l["guidance"]["event_points"]),
                points=sum(len(l["guidance"]["event_points"]) for l in labels),shots=shots)
    write_json(WORK/f"review-v2/{name}.stats",stats.result())
    write_json(output,record)
    return record

def main():
    for x in [WORK/"review-v2",MARK/"labels",MARK/"data/chunk-000",MARK/"meta"]:
        x.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=[]
        for row in pool.map(prepare,range(50)):
            rows.append(row)
            print(row["episode"],row["segments"],flush=True)
    tasks={};episodes=[];stats=[];raw=raw_manifest(TASK)["raw"]
    spans={k:{"raw":[],"marked":[]} for k in PHASES}
    write_json(B/"public/cabinet-review41-local.json",rows)
    for i,row in enumerate(rows):
        row.pop("shots")
        name=f"episode_{i:06}"
        rel=f"data/chunk-000/{name}.parquet"
        texts=[json.loads(l)["task"] for l in (MARK/f"labels/{name}.jsonl").read_bytes().splitlines()]
        ids=[tasks.setdefault(s,len(tasks)) for s in texts]
        table=replace_column(pq.ParquetFile(MARK/rel).read(),"task_index",ids)
        cols=["observation.state","action","frame_index","index","episode_index"]
        assert table.select(cols).equals(pq.read_table(RAW/rel,columns=cols))
        pq.write_table(table,MARK/rel)
        st=copy.deepcopy(STATS[i])
        st["stats"][HEAD]=read(WORK/f"review-v2/{name}.stats")
        st["stats"]["task_index"]=numeric_stats(np.array(ids))
        stats.append(st)
        episodes.append(dict(episode_index=i,length=len(ids),tasks=list(dict.fromkeys(texts))))
        for x in row["segments"]:
            for view,root in (("raw",RAW),("marked",MARK)):
                spans[x["phase"]][view].append(dict(raw[i],root=str(root),spans=[[x["start"],x["stop"]]]))
    meta=read(RAW/"meta/info.json")
    meta.update(total_tasks=len(tasks))
    write_json(MARK/"meta/info.json",meta)
    write_jsonl(MARK/"meta/episodes.jsonl",episodes)
    write_jsonl(MARK/"meta/episodes_stats.jsonl",stats)
    write_jsonl(MARK/"meta/tasks.jsonl",[dict(task=s,task_index=i) for s,i in tasks.items()])
    write_json(WORK/"windows.json",spans)
    write_json(B/"public/cabinet-audit-1212.json",dict(mark_version="handle-center-v2",rows=rows,frames=sum(r['frames'] for r in rows),
               phase_frames={k:sum(r['spans'][0][1]-r['spans'][0][0] for r in v["raw"]) for k,v in spans.items()}))
    print("completed",len(rows),flush=True)

if __name__=="__main__":main()
