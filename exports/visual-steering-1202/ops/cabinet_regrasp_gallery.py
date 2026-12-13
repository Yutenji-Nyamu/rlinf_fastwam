"""Export four native action-aligned views per case. No upsampling or synthesized frames."""
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from cabinet_regrasp_teacher import WORK, CANDIDATES, BASE, read


def img(a):
    b=io.BytesIO()
    Image.fromarray(a).save(b,format="JPEG",quality=91)
    return base64.b64encode(b.getvalue()).decode()


def gallery():
    data=[]
    for seed in CANDIDATES:
        root=WORK/f"seed-{seed}"
        attempts=sorted(root.glob("try-*"))
        latest=attempts[-1]
        if (root/"chosen.json").exists():
            latest=root/read(root/"chosen.json")["directory"]
        if not (latest/"entry.json").exists():continue
        d=read(latest/"entry.json")
        stages=read(latest/"stages.json") if (latest/"stages.json").exists() else []
        d["success"]=(latest/"success.json").is_file()
        d["stages"]=stages
        d["tries"]=len(attempts)
        d["history"]=[]
        for a in attempts:
            log=(a/"run.log").read_text(errors="replace").strip().splitlines()
            if not log:continue
            names=[s["stage"] for s in read(a/"stages.json")] if (a/"stages.json").exists() else []
            d["history"].append(dict(last=names[-1] if names else None,result=log[-1][:112],options=read(a/"options.json")))
        stops={s["stage"]:s["stop"] for s in stages}
        low=d["prefix"]
        high=max(low,len(list((latest/"native_steps/teacher").glob("*.npz")))+low-1)
        d["steps"]=[low,stops.get("regrasp",low),stops.get("lift",high),high]
        d["views"]={"head":[],"left_wrist":[]}
        for step in d["steps"]:
            frame=latest/f"native_steps/teacher/step-{min(high,step):06d}.npz"
            if not frame.exists():break
            with np.load(frame) as f:
                for k in d["views"]:d["views"][k].append(img(f[k]))
        if len(d["views"]["head"])!=4:continue
        # Baseline frames use the closest preceding real policy observation.
        d["baseline"]=[]
        for step in d["steps"]:
            t=step//50*50
            with np.load(BASE/f"seed-{seed}/input-{t:04d}.npz") as f:
                d["baseline"].append([t,img(f["head"])])
        data.append(d)
    print(json.dumps(data))
    print(" "*7600)
    print("rendered",len(data))

if __name__=="__main__":gallery()
