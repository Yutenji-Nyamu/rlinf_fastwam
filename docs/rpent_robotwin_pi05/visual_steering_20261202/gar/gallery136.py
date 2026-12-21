"""Collect original GAR observations and the commands surrounding sparse targets."""
import sys
import json
import base64
import io
from PIL import Image
from pathlib import Path
import numpy as np

SEEDS = [553,514,889,679,859,1873,1258,1692,61,1519,1176,1008,281,1805,1471,563]


def read(p):
    return json.loads(p.read_bytes())


def cases(root):
    s = root / "guided-selection"
    out = {}
    for spec in read(s / "candidates.json"):
        if spec["step"] != 44000:
            continue
        for seed in SEEDS:
            case = s/"rollouts"/spec["label"]/"formal/A"/f"seed-{seed}"
            start = np.array(read(case/"initial.json")["xyz"])
            stats = read(case/"result.json")
            with np.load(case/"scorer.npz",allow_pickle=False) as p:
                m = p["step_xyz_tcp_grip_qpos"]
            chunks = [json.loads(x) for x in (case/"chunks.jsonl").read_bytes().splitlines()]
            front, goals = {}, []
            for c in chunks:
                pos = c["start"]
                if pos <= 300:
                    with np.load(case/f"input-{pos:04}.npz",allow_pickle=False) as p:
                        img=io.BytesIO()
                        Image.fromarray(p["head"]).save(img,format='PNG',compress_level=1)
                        front[pos] = base64.b64encode(img.getvalue()).decode()
                        if pos == 0:
                            first = np.rad2deg(p["actions"][:,:6].astype(float))
                            assert p['head'].shape == (240,320,3)
                for goal in c["gar"]["goals"]:
                    t = pos + goal["slot"]
                    goals.append([t,goal["role"],t<=len(m),goal["values"]])
            lift = m[:,3] - start[0,2]
            pull = start[1,1]-m[:,5]
            xy = m[:,1:3]-m[:,4:6]
            offset = np.linalg.norm(m[:,1:3]-start[0,:2],axis=1)
            j = int(np.argmax(abs(first[48]-first[47])))
            turn = []
            for c in chunks[:6]:
                t=c["start"]
                turn.append([t,c["gar"]["phase"]])
            out.setdefault(seed,[]).append(dict(
              k=spec["budget"],win=stats["native_success"],steps=stats["steps"],
              arm=np.round(first,3).tolist(), joint=j+1,
              shift=np.round(offset[:100]*1e3,1).tolist(),
              lift=round(1000*float(lift.max()),1), pull=round(1000*float(pull.max()),1),
              last=np.round(xy[-1]*1000,1).tolist(), lowest=round(1000*float(pull[199:].min()),1),
              actual=np.round(1000*(m[46:50,7:10]-start[0]),2).tolist(),
              phases=turn, goals=goals, frames=front, final=base64.b64encode((case/"final.png").read_bytes()).decode()))
    return out


if __name__ == "__main__":
    print(json.dumps(cases(Path(sys.argv[1]))))
