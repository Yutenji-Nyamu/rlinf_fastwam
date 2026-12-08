"""Select the tested action-expert activation policy using paired, two-rank measurements."""
from datetime import datetime
import json
from pathlib import Path
from statistics import median
from size_activation_policy import SIX_JOINT_LAYERS

def summarize(folder):
    rows=[json.loads((folder/f"rank-{i}.json").read_bytes()) for i in (0,1)]
    modes={}
    for pair in zip(*rows,strict=True):
        key=len(pair[0]["retained"])
        if not all(r["retained"]==pair[0]["retained"] for r in pair):raise ValueError("Rank policies differ")
        m=modes.setdefault(key,dict(seconds=[],phases=[],max_allocated_gib=0,max_reserved_gib=0,loss_diff=0,
                                    gradient_diff=0,update_diff=0,gradient_elements=0))
        m["seconds"].extend(map(max,zip(*(r["seconds"] for r in pair),strict=True)))
        m["phases"].extend(max(aligned,key=sum) for aligned in zip(*(r["phase_seconds"] for r in pair),strict=True))
        for comp in zip(*(r["comparisons"] for r in pair),strict=True):
            m["gradient_elements"]=sum(x["gradient"]["elements"] for x in comp)
            for x in comp:
                m["loss_diff"]=max(m["loss_diff"],x["loss_abs"])
                m["gradient_diff"]=max(m["gradient_diff"],x["gradient"]["max_abs"])
                m["update_diff"]=max(m["update_diff"],x["updated_prompt"]["max_abs"])
        for r in pair:
            for name in ("allocated","reserved"):
                field="max_"+name+"_gib"
                m[field]=max(m[field],r[name+"_bytes"]/2**30)
    for m in modes.values():
        if len(m["seconds"])!=20 or m["gradient_elements"]<1_000_000:raise ValueError("Incomplete two-pass action-expert trial")
        m["median_s"]=median(m["seconds"])
        m["median_forward_backward_update_s"]=[median(column) for column in zip(*m["phases"])]
    gained=modes[6]["median_s"] < modes[0]["median_s"]
    equal=all(modes[6][k]==0 for k in ("loss_diff","gradient_diff","update_diff"))
    return dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),run=folder.name,
                checkpoint=json.loads((folder/"request.json").read_bytes())["step"],
                layers=list(SIX_JOINT_LAYERS) if gained and equal else [],modes=modes,
                profiler=[json.loads(f.read_bytes()) for f in sorted(folder.glob("kernel-profile-*.json"))])
