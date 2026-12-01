"""Compare each variant to its same-card baseline with the frozen formal policy."""
import json
from pathlib import Path
import sys

import numpy as np


def compare(formal, box, gpu):
    kit = Path.home()/"deployment-20261130/dojo-kit-reuse56"
    sys.path.insert(0, str(kit))
    from compare import load
    code = (kit/"policy_compare.py").read_text()
    before = "len(lhs) == 4"
    if code.count(before) != 1:
        raise RuntimeError("Unexpected frozen-policy comparison")
    scope = {"__name__": "prelude_reference_policy"}
    exec(compile(code.replace(before, "len(lhs) in (1, 2)"), str(kit/"policy_compare.py"), "exec"), scope)
    # All three arms use identical frozen weights; load them only once in this process.
    factory = scope["get_model"]
    loaded = None
    def load_model(config):
        nonlocal loaded
        if loaded is None:
            loaded = factory(config)
        return loaded
    scope["get_model"] = load_model
    base = box/f"g{gpu}-base"
    base_data = load(base)
    result = {}
    for label in ("repeat", "three"):
        other = box/f"g{gpu}-{label}"
        other_data = load(other)
        paired = []
        if base_data.keys() != other_data.keys():
            raise ValueError("Mismatched layouts")
        for layout in base_data:
            with np.load(base_data[layout][1], allow_pickle=False) as a, np.load(other_data[layout][1], allow_pickle=False) as b:
                row = dict(layout=layout, exact={k:bool(np.array_equal(a[k],b[k])) for k in
                    ("actions","rewards","counts","success","terminations","truncations","stage_steps") if k in a},
                    state_max_abs={k:float(np.abs(a[k]-b[k]).max()) for k in ("state","state_after")})
                for key in ("poses","poses_after"):
                    x,y=a[key],b[key]
                    row[key+"_max_mm"]=float(np.max(np.linalg.norm(x[...,:3]-y[...,:3],axis=-1))*1000)
                    q,r=x[...,3:],y[...,3:]
                    cos=np.abs(np.sum(q*r,axis=-1))/(np.linalg.norm(q,axis=-1)*np.linalg.norm(r,axis=-1))
                    row[key+"_max_degrees"]=float(np.degrees(2*np.arccos(np.clip(cos,0,1))).max())
                row["camera_mae"]={}
                for suffix in ("","_after"):
                    head=np.abs(a["head"+suffix].astype(np.int16)-b["head"+suffix])
                    wrists=np.abs(a["wrists"+suffix].astype(np.int16)-b["wrists"+suffix])
                    row["camera_mae"]["initial" if not suffix else "after50"]=[
                        float(head.mean()),float(wrists[:,0].mean()),float(wrists[:,1].mean())]
                paired.append(row)
        result[label] = dict(paired=paired, same_noise_policy=scope["compare_actions"](formal, base, other))
    return result


if __name__ == "__main__":
    formal, box, gpu = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    (box/"policy.json").write_text(json.dumps(compare(formal, box, gpu)))
