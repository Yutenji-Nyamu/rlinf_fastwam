"""Replay issued commands, compare against all episodes and self-corrections."""
from pathlib import Path
import json,numpy as np
from size_runtime import B,EVALUATION
from cabinet_experiment import read,save,BANK
from cabinet_recenter_slots import wants_release
BASE=EVALUATION/'cabinet-regrasp50k-best-cabinet-train-origin192-v1/formal/A'
WORK=B/'size-ranking-1207/cabinet-priority/recenter-v1'
CASES=(1176,1471,1681,1805)

def audit():
    alerts={}
    for seed in read(BANK)['seeds']:
        p=BASE/f'seed-{seed}'
        initial=read(p/'initial.json')['xyz']
        states=np.load(p/'scorer.npz')['step_xyz_tcp_grip_qpos']
        for chunk in map(json.loads,(p/'chunks.jsonl').read_text().splitlines()):
            start=chunk["start"]
            if chunk['route']!=['task']:continue
            with np.load(p/f'input-{start:04}.npz') as f:actions=f['actions']
            if actions[:,6].max()<.20:continue
            for t in range(start+1,chunk["end"]):
                x=states[t-1]
                if wants_release(x[1:4],x[4:7],x[7:10],initial,x[13],True,actions[t-start:]):
                    alerts[str(seed)]=dict(prefix=t,start=start,dx=round(float(x[1]-x[4]),4),original=read(p/'result.json')['native_success'])
                    break
            if str(seed) in alerts:break
    save(WORK/'triggers.json',alerts)
    print(alerts)
if __name__=='__main__':audit()
