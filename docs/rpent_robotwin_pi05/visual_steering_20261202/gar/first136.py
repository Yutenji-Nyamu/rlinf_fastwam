"""Paired prefix response and exact-slot discontinuities on completed rollouts."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def span(x):
    return [round(float(v), 3) for v in np.percentile(x, [0, 25, 50, 75, 95, 100])]


def audit(root, demos):
    s = root / "guided-selection"
    out = []
    for spec in read(s / "candidates.json"):
        r = read(s / (spec['label'] + ".json"))
        d = s / "rollouts" / spec['label'] / "formal/A"
        k = r["budget"]
        if k == 0:
            refs, failed = {}, set(r["failed"])
        samples = []
        for case in sorted(d.glob("seed-*")):
            seed = int(case.name[5:])
            if not (case / "result.json").exists():
                continue
            first = json.loads((case / "chunks.jsonl").read_bytes().splitlines()[0])
            with np.load(case/"input-0000.npz", allow_pickle=False) as p:
                cmd = np.rad2deg(p["actions"][:, :6].astype(float))
                hashes = [hashlib.sha256(p[f].tobytes()).digest() for f in ("model_head","wrists","state")]
            sig = (hashes, first["instruction"], first["noise_seed"])
            forced = {i["slot"] for i in first["gar"]["goals"] if i["offset"] == 0}
            if k == 0:
                refs[seed] = (sig, cmd)
            else:
                assert 49 in forced
            orig, base = refs[seed]
            a = np.abs(cmd[48]-cmd[47])
            b = np.abs(cmd[49]-cmd[48])
            j = a.argmax()
            mask = [t for t in range(48) if t+1 not in forced]
            before = np.abs(cmd[mask]-base[mask])
            with np.load(case/"scorer.npz", allow_pickle=False) as p:
                m = p["step_xyz_tcp_grip_qpos"]
            samples.append(dict(seed=seed, success=seed not in r["failed"], paired=sig==orig,
                      old_win=seed not in failed, joint=int(j+1), jump=float(a[j]), after=float(b[j]),
                      net=float(abs(cmd[49,j]-cmd[47,j])), joint6=cmd[48,5],
                      actual_mm=float(1000*np.linalg.norm(m[48,7:10]-m[47,7:10])),
                      changed=float(before.max()), mae=float(before.mean())))
        assert len(samples)==192
        out.append(dict(step=r["step"],k=k,paired=sum(t["paired"] for t in samples),
                  prior_changed=sum(t["paired"] and t["changed"]>0.01 for t in samples),
                  before_mae=span([t["mae"] for t in samples if t["paired"]]),
                  angle49=span([t["joint6"] for t in samples]),
                  largest_joint=span([t["jump"] for t in samples]),
                  bands=[dict(low=lo,high=hi,n=len(sub),wins=sum(t["success"] for t in sub),
                          lost=sum(t["old_win"] and not t["success"] for t in sub),
                          joint6=sum(t["joint"]==6 for t in sub),
                          reverse=sum(t["after"]>0.5*t["jump"] and t["net"]<0.5*t["jump"] for t in sub),
                          tcp_motion_mm=span([t["actual_mm"] for t in sub]) if sub else None)
                        for lo,hi in ((0,30),(30,90),(90,135),(135,1000))
                        for sub in [[t for t in samples if lo<=t["jump"]<hi]]]))
    import pyarrow.parquet as pq
    expert=[]
    for i in range(50):
        p=demos / f"data/chunk-000/episode_{i:06d}.parquet"
        v=np.rad2deg(np.asarray(pq.read_table(p,columns=['action'],use_threads=False)['action'].to_pylist())[:65,:6])
        expert.append([float(np.abs(np.diff(v,axis=0)).max()),float(v[48,5])])
    return dict(quantiles=[0,25,50,75,95,100], rows=out,
                expert_max_jump_first65=span([x[0] for x in expert]),expert_q6_at49=span([x[1] for x in expert]))


if __name__=="__main__":
    source=next(x["canonical_root"] for x in read(Path(sys.argv[2]))['sources'] if x["name"]=='put_object_cabinet')
    print(json.dumps(audit(Path(sys.argv[1]), Path(source))))
