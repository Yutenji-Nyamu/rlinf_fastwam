"""Can the old first empty-grasp response be timed from the current wrist view?"""
import os,sys,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from watch180_replay import H,read,HERE
sys.path.insert(0,str(HERE.parent))
from wrist177 import finger_edge
def classify(wrist,q):
    # Current closed command plus wrist appearance near the observed empty-jaw edge.
    # Threshold selected on these records. Report off-target flags as well.
    return q[6]<.2 and 260<=finger_edge(wrist)<270
def main():
    counts=defaultdict(Counter);trials=[]
    for rec in read(H/'matrix175.json')['records']:
        model=int(rec['label'].split('-')[4])
        for f in sorted((H/'rollouts'/rec['label']/'formal/A').glob('seed-*/reaction.jsonl')):
            final=read(f.parent/'result.json')
            for row in map(json.loads,f.read_text().splitlines()):
                mode=row['outcome']
                changed=mode in ('regenerated','prefix')
                if changed and (row['stop'] or row['start'])!=row['start']+100:break
                t=row['start']+100
                if t>=final['steps']:break
                with np.load(f.parent/('input-%04d.npz'%t))as a:
                    wrist=a['wrists'][0];q=a['state']
                alert=bool(classify(wrist,q))
                if changed:assert row['decision']['reason']=='empty_grip'
                if alert or changed:
                    trials.append(dict(seed=row['seed'],model=model,style=rec['style'],t=t,
                      empty_response=changed,alert=alert,edge=finger_edge(wrist),q6=float(q[6])))
                for k in (str(model),'all'):
                    counts[k].update(views=1,empty=changed,alert=alert,both=changed and alert)
                if changed:break
    assert counts['all']['empty']==29
    print(json.dumps(counts))
    (HERE/'watch180_grasp.json').write_text(json.dumps(dict(groups=counts,trials=trials),indent=2))
if __name__=='__main__':
    os.nice(15)
    main()
