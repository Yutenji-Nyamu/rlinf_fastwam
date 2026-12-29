"""Join the two sets of physical receipts without rerunning simulation."""
import csv,sys
from collections import Counter
from statistics import median
import semantic186 as se
from semprune186 import OUT,MODES
from semprune_pair186 import MODES as PAIR


def report():
    scenes=se.read(OUT/'scenes.json')
    second=se.H/'semprune_pair186'
    assert scenes==se.read(second/'scenes.json')
    for t,s,name,count in scenes:
        full=se.read(OUT/'full'/f'{t}-{s}.json')
        assert full['stable'] and full['ok']
        for mode in (*MODES,*PAIR):
            root=OUT if mode in MODES else second
            p=root/mode/f'{t}-{s}.json'
            z=se.read(p)
            assert z['mode']==mode and z['budget']==count and z['recipe']==name
            assert z['source_hash']==full['source_hash'] and (z['t'],z['seed'])==(t,s)
            arms=Counter((a,k)for a,j,k,name in z['removed']if j!=2)
            pose=sum(n==2 for n in arms.values())
            jaw=sum(j==2 for a,j,k,name in z['removed'])
            yield dict(t=t,seed=s,recipe=z['recipe'],mode=mode,before=count,after=count-pose-jaw,
                       fields_dropped=len(z['removed']),first_hand=z['first_hand'],grasp=z['grasp'],
                       close=z['close'],ok=int(z['ok']),stable=int(z['stable']),steps=z['n'],
                       lift_mm='|'.join(f'{v:.1f}'for v in z['max_lift_mm']),
                       removed='|'.join(f'{a}.{j}.{k}.{event}'for a,j,k,event in z['removed']),
                       receipt=p.relative_to(se.H).as_posix(),command_sha256=z['sha'],
                       source_sha256=z['source_hash'])


if __name__=='__main__':
    batch=list(report())
    if '--csv'in sys.argv:
        w=csv.DictWriter(sys.stdout,fieldnames=batch[0],lineterminator='\n')
        w.writeheader()
        w.writerows(batch)
    else:
        for mode in (*MODES,*PAIR):
            rows=[x for x in batch if x['mode']==mode]
            print(mode,sum(x['ok']for x in rows),sum(x['stable']for x in rows),
                  [sum(x['stable']for x in rows if x['t']==t)for t in range(5)],
                  median(x['after']for x in rows))
        for x in batch[::len(MODES)+len(PAIR)]:
            rows=[z for z in batch if (z['t'],z['seed'])==(x['t'],x['seed'])]
            print(x['t'],x['seed'],x['recipe'],x['before'],x['grasp'],x['close'],
                  ''.join(str(y['stable'])for y in rows),rows[-1]['after'],
                  [z['lift_mm']for z in rows[:3]+rows[5:7]])
