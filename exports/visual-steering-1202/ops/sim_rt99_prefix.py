"""Can an earlier native camera recording serve a different policy? Read-only archive test.
Only initial state, scene ID, prior executed commands, prior capture times and current state
are used to decide a hit. The new RGB is opened to audit that decision, never to form the key.
"""
from pathlib import Path
from collections import Counter
import hashlib
import os,sys,json,time
import numpy as np
from openpi import transforms

BANK='cabinet-train-origin192-v1'
TAGS=['fixed73-task-50000','fixed73-regrasp-46500','placement75-route-only-44500',
      'placement75-final-25000','retry75-early-22500']
RESIZE=transforms.ResizeImages(224,224)

def read(p):
    return json.loads(p.read_bytes())

def digest(data):
    return hashlib.sha256(data).digest()

def views(rgb):
    raw=[digest(im.tobytes()) for im in rgb]
    outputs=RESIZE({'image':{str(i):im for i,im in enumerate(rgb)}})['image']
    return raw+[digest(outputs[str(i)].tobytes()) for i in range(3)]

def twin(src,seed):
    folder=src/f'seed-{seed}'
    meta=read(folder/'initial.json')
    init={k:meta[k]for k in ('seed','task','camera','tcp','initial_qpos','xyz')}
    h=hashlib.sha256(json.dumps(init,sort_keys=True).encode())
    timeline={}
    rows=list(map(json.loads,(folder/'chunks.jsonl').read_bytes().splitlines()))
    with np.load(folder/'scorer.npz') as f:
        progress=f['step_xyz_tcp_grip_qpos']
    prev=0
    for r in rows:
        t=r['start']
        assert t==prev
        with np.load(folder/f'input-{t:04d}.npz') as f:
            state=f['state']
            h.update(np.asarray(t,dtype=np.int64).tobytes())
            h.update(state.tobytes())
            key=h.digest()
            # No current or future policy action enters the camera key.
            head,wrists=f['head'],f['wrists']
            assert np.array_equal(head,f['model_head'])
            assert head.shape==(240,320,3) and wrists.shape==(2,240,320,3)
            timeline[key]=(t,views([head,*wrists]))
            u=r['end']
            cmd=f['actions'][:u-t]
            assert cmd.shape==(u-t,14)
        h.update(cmd.tobytes())
        h.update(progress[t:u].tobytes())
        prev=u
    assert len(timeline)==len(rows)
    return timeline

def inspect(a,b):
    score=Counter(n=len(b),seeds=1)
    diff=[]
    for key,(t,actual)in b.items():
        if key not in a:
            score['miss']+=1
            if not diff:diff.append(t)
            continue
        before,expected=a[key]
        assert before==t
        score['hits']+=1
        score['hits_moving']+=int(t>0)
        for label,i in [('raw',0),('model',3)]:
            score[label+'_diff']+=int(expected[i:i+3]!=actual[i:i+3])
            for c,view in enumerate(('head','left','right')):
                score[label+'_'+view]+=int(expected[i+c]!=actual[i+c])
    score['fully_served']=int(not diff)
    return score,diff

def audit_twin(s,d):
    base=s.parents[1]
    panel=read(base/'public'/(BANK+'.json'))['seeds']
    assert len(panel)==192
    ev=Path('/data2/chenyiteng/results/size-ranking-1207/evaluation96')
    roots=[ev/f'cabinet-{tag}-{BANK}'/'formal/A'for tag in TAGS]
    totals={}
    rare={}
    start=time.perf_counter()
    for j,seed in enumerate(panel):
        results=[twin(root,seed)for root in roots]
        for n,b in enumerate(results):
            for i,a in enumerate(results):
                if i==n:continue
                key=TAGS[i]+' -> '+TAGS[n]
                counter,diff=inspect(a,b)
                totals.setdefault(key,Counter()).update(counter)
                if diff:rare.setdefault(key,[]).append([seed,diff[0]])
        if j%20==0:
            print('twin',j,round(time.perf_counter()-start,1),flush=True)
    return dict(total=totals,first_miss=rare)

def audit_dojo(s):
    records=[]
    for i in (1,2):
        a,b=[s/'accel65'/f'{r}65/{i}/case/worker'for r in ('live','recheck')]
        ids=read(a/'reset-audit.json')['layout_ids']
        assert ids==read(b/'reset-audit.json')['layout_ids']
        for t in (0,50):
            pair=[]
            for p in (a,b):
                with np.load(p/f'input{t}.npz')as f:
                    head,wrist,state=f['main'],f['wrists'],f['state']
                    physical=[None]*4+[(f[f'physics{j}'],f[f'world{j}'],f['view'][j-4])for j in range(4,8)]
                act=np.load(p/'act0.npy') if t else np.zeros((8,0,14),'f')
                pair.append((state,act,physical,[views([head[j],*wrist[j]])for j in range(8)]))
            for j in range(8):
                old,new=pair
                records.append(dict(batch=i,row=j,step=t,layout=ids[j],
                    same_state=np.array_equal(old[0][j],new[0][j]),same_actions=np.array_equal(old[1][j],new[1][j]),
                    same_physics=(np.array_equal(old[2][j][0],new[2][j][0]) if j>=4 else None),
                    same_world=(np.array_equal(old[2][j][1],new[2][j][1]) if j>=4 else None),
                    same_camera=(np.array_equal(old[2][j][2],new[2][j][2]) if j>=4 else None),
                    equal=[x==y for x,y in zip(old[3][j],new[3][j])]))
    return records

def main(s,d):
    assert os.sched_getaffinity(0)<=set(range(44,52)) and os.getpriority(os.PRIO_PROCESS,0)==19
    r=audit_dojo(s)
    (d/'dojo.json').write_text(json.dumps(r))
    print('dojo',len(r),flush=True)
    (d/'twin.json').write_text(json.dumps(audit_twin(s,d)))
    print('complete',flush=True)

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
