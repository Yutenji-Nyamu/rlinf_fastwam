"""Test scene identity on paired real RoboScope CPU recordings before considering image reuse."""
from pathlib import Path
import hashlib,json,sys,os
import numpy as np

def audit(root):
    ev=Path('/data2/chenyiteng/results/size-ranking-1207/evaluation96')
    base=root/'survey79'
    records=[]
    for alt in sorted((root/'loop86').glob('*.npz')):
        seed=int(alt.stem)
        with np.load(alt)as r:
            left={int(k):(b,c)for k,b,c in zip(r['step'],r['body'],r['eye'])}
        with np.load(base/alt.stem/'frames.npz')as r:
            right={int(k):(b,c)for k,b,c in zip(r['steps'],r['bodies'],r['cameras'])}
        spec=json.loads((base/alt.stem/'events.json').read_bytes())
        assert spec['digest']==json.loads((base/'53/events.json').read_bytes())['digest']
        for t in sorted(set(left)&set(right)):
            bodies,cameras=left[t]
            eq=[np.array_equal(one,two)for one,two in zip(cameras,right[t][1])]
            same=np.array_equal(bodies,right[t][0])
            frames=[]
            for tag in ('fixed73-task-50000','placement75-route-only-44500'):
                case=ev/f'cabinet-{tag}-cabinet-train-origin192-v1/formal/A/seed-{seed}'
                with np.load(case/f'input-{t:04d}.npz')as f:
                    frames.append([hashlib.sha256(x.tobytes()).digest()for x in (f['head'],*f['wrists'])])
            pixels=[a==b for a,b in zip(*frames)]
            records.append(dict(seed=seed,t=t,bodies=same,cameras=eq,pixels=pixels))
    assert len({x['seed']for x in records})==13
    return records

if __name__=='__main__':
    assert os.sched_getaffinity(0)<=set(range(44,52)) and os.getpriority(os.PRIO_PROCESS,0)==19
    root=Path(sys.argv[1])
    rows=audit(root)
    (root/'rt99/motion.json').write_text(json.dumps(rows))
    print(len(rows),rows[0])
