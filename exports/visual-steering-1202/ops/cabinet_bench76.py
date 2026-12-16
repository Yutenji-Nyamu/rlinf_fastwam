"""CPU replay check for the fixed-batch cabinet prompts. Does not require Vulkan."""
import json, sys, os, time, subprocess, resource
from pathlib import Path
import numpy as np

def main(folder):
    from size_runtime import EVALUATION
    from cabinet_route75 import preview
    from cabinet_preview75 import api, predict
    src=EVALUATION/'cabinet-fixed73-recenter-44500-cabinet-train-origin192-v1/formal/A'
    def sample(seed,start,mode):
        p=src/f'seed-{seed}'
        chunks=[json.loads(k) for k in (p/'chunks.jsonl').read_bytes().splitlines()]
        tape=[]
        for c in chunks:
            j=c['start']
            if j>start:break
            with np.load(p/f'input-{j:04}.npz') as d:tape.append(d['actions'][:50 if j==start else c['end']-j])
        actions=np.vstack(tape)
        xyz=np.asarray(json.loads((p/'initial.json').read_bytes())['xyz'])
        if start:
            with np.load(p/'scorer.npz')as d:xyz=d['step_xyz_tcp_grip_qpos'][start-1,1:7].reshape((2,3))
        assert len(actions)==start+50
        return (mode,seed,actions,xyz)
    inputs=[sample(819,0,'push'),sample(819,50,'push'),sample(1097,250,'carry'),sample(281,0,'push')]
    rows=[]
    for label in ('once','imported'):
        if label=='imported':
            begin=time.monotonic()
            sim=api()
            init=time.monotonic()-begin
        for mode,seed,tape,xyz in inputs:
            t=time.monotonic()
            if label=='once':result=preview(mode,seed,tape,xyz)
            else:
                data=predict(sim,seed,tape,mode)
                assert np.max(abs(xyz-np.asarray(data['entry'])))<1e-5
                result=data['alert']
            rows.append(dict(kind=label,seed=seed,count=len(tape),alert=result,seconds=time.monotonic()-t))
            print('timing',rows[-1],flush=True)
    assert [a['alert']for a in rows[:4]]==[a['alert']for a in rows[4:]]
    summary=dict(rows=rows,init=init,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (folder/'cpu.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    main(Path(sys.argv[1]))
    os._exit(0)
