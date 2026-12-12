"""Compare recorded grasp and pull targets with projected simulator contacts."""
import json
import numpy as np
from cabinet_experiment import B, SCREEN, read, save

ROOT=B/"size-ranking-1207/cabinet-priority"

def project(x):
    # Fixed 640x480 extrinsics from this ALOHA clean archive.
    a,b,c=x
    return 717.28436*np.array([a+.032, -.8*b-.6*c+.45])/(.6*b-.8*c+1.35)+[320.,240.]


def main():
    data=read(B/"public/cabinet-audit-1212.json")
    assert data["mark_version"]=="handle-center-v2"
    offset=np.array(read(ROOT/"pilot-0/result.json")["offset"])
    rows=[]
    for record in data["rows"]:
        i=record["episode"]
        seed=record["seed"]
        sim=read(SCREEN/f"{seed}.json")
        labels=(ROOT/f"aligned-v2/labels/episode_{i:06}.jsonl").read_bytes().splitlines()
        assert len(labels)==record["frames"]
        row=dict(episode=i,seed=seed)
        rows.append(row)
        if "initial_xyz" not in sim:
            row["reference"]="image_only"
            continue
        row["reference"]="screened_drawer_geometry"
        bar=np.array(sim["initial_xyz"][1])+offset
        for name,frame,dy,kind in (
            ("handle",record["segments"][1]["start"],0,"source"),
            ("pull",record["handle"],-.16,"target")):
            point,=json.loads(labels[frame])["guidance"]["event_points"]
            assert point["kind"]==kind and point["arm"]=="right"
            uv=project(bar+[0.,dy,0.])
            row[name]=round(float(np.linalg.norm(np.asarray(point["uv"])-uv)),4)
    errors=np.array([[r["handle"],r["pull"]]for r in rows if "handle"in r])
    assert len(rows)==50 and len(errors)>0
    report=dict(width=640,height=480,compared=len(errors),units="euclidean_px",
                median=np.median(errors,axis=0).round(4).tolist(),maximum=errors.max(0).tolist(),rows=rows)
    save(B/"public/cabinet-points-v2.json",report)
    print(report["compared"],report["median"],report["maximum"])


if __name__=="__main__":
    main()
