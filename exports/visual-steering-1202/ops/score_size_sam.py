"""Compare original clicks and SAM points to reviewed RGB silhouettes; score the tracker against logged poses."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

def summarize(values):
    return None if not values else round(float(np.median(values)),2)

def score_clicks(sam, polys, rollouts, out):
    rows=[]
    canvas=Image.new("RGB",(4*240,3*200),(25,30,35))
    draw=ImageDraw.Draw(canvas)
    for r in sam["records"]:
        s=str(r["seed"])
        if s not in polys:
            continue
        poly=np.array(polys[s],dtype=np.int32)
        result={"seed":r["seed"]}
        png=rollouts/f"seed-{s}"/"policy/initial-head.png"
        img=Image.open(png).convert("RGB")
        p=ImageDraw.Draw(img)
        p.polygon([tuple(v) for v in polys[s]],outline=(20,150,0),width=1)
        for name,uv in (("direct",r["agent_uv"]),("click_box_sam",r["click_box_sam"]["uv"]),
                        ("agent_box_sam",r["agent_box_sam"]["uv"])):
            result[name]={"uv":uv,"clearance_px":round(cv2.pointPolygonTest(poly,tuple(map(float,uv)),True),2) if uv else None}
        u,v=r["agent_uv"]
        p.ellipse((u-6,v-6,u+6,v+6),outline=(220,20,40),width=2)
        u,v=r["agent_box_sam"]["uv"]
        p.line((u-4,v,u+4,v), fill=(5,65,235),width=2)
        p.line((u,v-4,u,v+4),fill=(5,65,235),width=2)
        i=len(rows);x,y=(i%4)*240,(i//4)*200
        canvas.paste(img.resize((240,180)),(x,y))
        draw.text((x+4,y+181),s, fill="white")
        rows.append(result)
    canvas.save(out/"size-sam-direct-box.jpg",quality=91)
    return {"cases":rows,"summary":{method:{"hits":sum(r[method]["clearance_px"] is not None and r[method]["clearance_px"]>=0 for r in rows),
            "median_inside_px":summarize([r[method]["clearance_px"] for r in rows if r[method]["clearance_px"] is not None])}
            for method in ("direct","click_box_sam","agent_box_sam")}}


def score_poses(cases):
    results={}
    for p in cases:
        if not (p/"vision.jsonl").is_file():
            continue
        gt={r["step"]:r for r in map(json.loads,(p/"poses.jsonl").read_text().splitlines())}
        for f in (p/"vision-v1.jsonl",p/"vision-v2.jsonl",p/"vision-v3.jsonl",p/"vision.jsonl"):
            if not f.exists(): continue
            rows=list(map(json.loads,f.read_text().splitlines()))
            err_xy,err_z,ms=[],[],[]
            visible,wrong=0,0
            for r in rows:
                pts=gt[r["step"]]["blocks"]
                ms.append(r["ms"])
                for name,item in r["blocks"].items():
                    visible+=int(item["visible"])
                    if not item.get("world_xyz"):continue
                    pred=np.asarray(item["world_xyz"])
                    ref=np.asarray(pts[name])
                    exy=np.linalg.norm(pred[:2]-ref[:2]);err_xy.append(100*exy)
                    err_z.append(100*abs(pred[2]-ref[2]))
                    wrong+=int(any(np.linalg.norm(pred-np.asarray(other))+.02<np.linalg.norm(pred-ref)
                                   for oid,other in pts.items() if oid!=name))
            results.setdefault(f.name,{})[p.name]={"instants":len(rows),"eligible":3*len(rows),
                "visible":visible, "xyz":len(err_xy),"closer_to_wrong_block_by_over_2cm":wrong,
                "median_xy_cm":summarize(err_xy),"p95_xy_cm":round(float(np.percentile(err_xy,95)),2) if err_xy else None,
                "median_z_cm":summarize(err_z),"median_inference_ms":summarize(ms)}
    return results


def score_same_agent(paired_turns,polys):
    samples=[]
    for f in sorted(paired_turns.glob("*.json")):
        row=json.loads(f.read_text())
        sample={k:row[k] for k in ("seed","model","effort","elapsed_s")}
        if "sam" in row:
            ref=np.asarray(polys[str(row["seed"])],np.int32)
            sample.update(direct_uv=row["response"]["uv"],model_box=row["response"]["box"],
                        sam_uv=row["sam"]["point"]["uv"],sam_server_ms=row["sam"]["model_ms"])
            for k in ("direct","sam"):
                uv=sample[k+"_uv"]
                sample[k+"_edge_distance_px"]=round(cv2.pointPolygonTest(ref,tuple(map(float,uv)),True),2) if uv else None
        else:
            sample.update(status="no_model_output")
        samples.append(sample)
    paired=[r for r in samples if r.get("sam_uv") and r.get("direct_uv")]
    summary={k:{"visible_target_hits":sum(r[k+"_edge_distance_px"]>=0 for r in paired),
                "median_edge_distance_px":summarize([r[k+"_edge_distance_px"] for r in paired])} for k in ("direct","sam")}
    return dict(attempted=len(samples),comparable=len(paired),summary=summary,samples=samples)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for a in ("sam","polys","rollouts","out"): ap.add_argument(a,type=Path)
    ap.add_argument("cases",type=Path,nargs="*")
    ap.add_argument("--paired-turns",type=Path)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    sam=json.loads(args.sam.read_text())
    evidence={"model":sam["model"],"upstream_commit":"2b90b9f5ceec907a1c18123530e92e794ad901a4",
        "weight_sha256":"7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
        "paired":score_clicks(sam,json.loads(args.polys.read_text()),args.rollouts,args.out),
        "tracker":score_poses(args.cases)}
    if args.paired_turns:
        evidence["same_online_agent"]=score_same_agent(args.paired_turns,json.loads(args.polys.read_text()))
    (args.out/"size-sam-results.json").write_text(json.dumps(evidence,indent=2))
    print(json.dumps({**evidence["paired"]["summary"],"tracker":evidence["tracker"].get("vision.jsonl")}))
