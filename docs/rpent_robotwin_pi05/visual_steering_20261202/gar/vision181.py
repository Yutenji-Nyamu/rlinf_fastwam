"""Shadow policy on the head and left-wrist RGB, current q and proposed trajectory.
The archive adapter selects an unassisted tape per episode. The policy never receives
episode IDs, outcomes, simulation state, future RGB or intervention logs.
"""
from pathlib import Path
import os,sys,json,time
import numpy as np
HERE=Path(__file__).resolve().parent
M=HERE.parent
sys.path.insert(0,str(M))
from observations177 import ARM,fk,rail
from wrist177 import finger_edge
H=M.parent/'handoff174/style-selection159'
direct=M/'round180watch/direct0'
def read(file):return json.loads(file.read_bytes())

def decide(reset_anchor,cam,head,wrist,state,plan):
    """Choose the first planned release in a visibly open and centered drawer."""
    release=np.flatnonzero(plan[:,6]>.2)
    if state[6]>.2 or not len(release):return None
    tray=rail(head,cam)
    if not (reset_anchor[1]-tray[1]>.110):return None
    index=int(release[0])
    target=fk(ARM,plan[index:index+1,:6])[0]
    offset=np.hypot(target[0]-reset_anchor[0],target[1]-tray[1])
    if not offset<.025:return None
    edge=int(finger_edge(wrist))
    late=bool(plan[index:,6].max()<=.80)
    narrow=edge>=180
    return dict(action=index,radial_mm=round(offset*1000,3),edge=edge,narrow=narrow,late=late,
                trigger=narrow or late)

def inputs(root,t):
    with np.load(root/f'input-{t:04d}.npz')as a:
        return [a[k]for k in ('head','wrists','state','actions')]

def scan():
    os.nice(10)
    data=[]
    for r in read(H/'matrix175.json')['records']:
        if '-90000-'not in r['label']:continue
        for case in sorted((H/'rollouts'/r['label']/'formal/A').glob('seed-*')):
            if not (case/'result.json').exists():continue
            rerun=direct/case.relative_to(H)
            root=rerun if (rerun/'result.json').exists()else case
            cam=read(root/'initial.json')['camera']
            anchor=rail(inputs(root,0)[0],cam)
            seen=[]
            for line in (root/'chunks.jsonl').read_text().splitlines():
                c=json.loads(line);t=c['start']
                assert not c['gar']['goals'] and t%100==0
                head,wrists,state,plan=inputs(root,t)
                before=time.perf_counter()
                rule=decide(anchor,cam,head,wrists[0],state,plan)
                cpu=round((time.perf_counter()-before)*1000,4)
                seen.append(dict(start=t,ms=cpu,rule=rule))
                if rule and rule['trigger']:break
            a=read(root/'result.json');b=read(case/'result.json')
            data.append(dict(seed=int(root.name.split('-')[1]),label=r['label'],style=r['style'],
                    from_direct=root==rerun,direct=bool(a['native_success']),official=bool(b['native_success']),
                    length=a['steps'],seen=seen))
    assert len(data)==768 and sum(d['from_direct']for d in data)==40
    assert sum(d['direct'] for d in data)==725 and sum(d['official']for d in data)==749
    write=HERE/'scan.json';write.write_text(json.dumps(data))
    print(len(data),sum(triggered(d)for d in data))
def triggered(d):return bool(d['seen'][-1]['rule']and d['seen'][-1]['rule']['trigger'])
def rootof(d):return (direct if d['from_direct']else H)/'rollouts'/d['label']/'formal/A'/('seed-'+str(d['seed']))
def key(d):return d['style']+'-'+str(d['seed'])
if __name__=='__main__':scan()
