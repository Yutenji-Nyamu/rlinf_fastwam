"""Compare the original demonstrations and revisions at the same initial scenes, without any training."""
import json,statistics as st
from collections import Counter
from switch155 import M,read,write
import numpy as np

def trajectory(name):
    with np.load(M/name) as z:
        e=json.loads(str(z['events']))
        j=e['release'][0]-1
        p=z['xyz'];q=z['commands']
        tip=z['tcp'][j,:3]
        return p,q,e,tip

def audit():
    out={}
    for version in ['frames152','frames155']:
        for r in read(M/version/'manifest.json'):
            style=r['style']
            if style not in ('fast','careful','lift_high'):continue
            i=r['seed']
            p,q,e,tip=trajectory(r['path'])
            b,u,a,normal=trajectory(f'variants152/{i}-normal.npz')
            baseline=read(M/f'teachers155/{i}.json')
            orig=baseline['normal']
            v=baseline['old_'+style] if version=='frames152' else r
            def delta(k):return round(v[k]-orig[k],3)
            def length(t,k):return t[k][1]-t[k][0]+1
            held=bool((p[e['across'][0]-1:e['release'][0],6]==3).all())
            err=float(np.linalg.norm(tip-normal)*1000)
            release=abs(delta('release_z'))<10 and delta('release_xy')<=5 and err<=12
            assert v['success'] and v['stable']
            locked_front=bool(np.array_equal(q[:e['lift'][0]-1],u[:a['lift'][0]-1]))
            locked_tail=bool(np.array_equal(q[e['release'][0]-3:],u[a['release'][0]-3:]))
            durations={k:length(e,k)-length(a,k) for k in e if k in a}
            near=[delta(k+'_near')for k in ('item','handle')]
            fit={'fast':near==[0,0] and delta('n')<0,
                 'careful':min(near)>0 and delta('n')>0,
                 'lift_high':locked_front and locked_tail and delta('z')>20}[style]
            rec=dict(seed=i,held=held,release=release,front=locked_front,tail=locked_tail,
                  height_mm=delta('z'),fit=fit,same_rules=held and release and fit,place_mm=delta('place_z'),
                  release_mm=delta('release_z'),tcp_mm=round(err,2),near=near,delta=durations)
            out.setdefault(style+'_'+version,[]).append(rec)
    report={}
    for k,rows in out.items():
        assert len(rows)==34
        summary={f:sum(x[f]for x in rows)for f in ('held','release','front','tail','fit','same_rules')}
        summary.update(place_10mm=sum(abs(x['place_mm'])<=10 for x in rows),
            release_10mm=sum(abs(x['release_mm'])<10 for x in rows),
            max_abs_release_mm=max(abs(x['release_mm'])for x in rows),
            changed_median_frames={f:st.median(x['delta'][f]for x in rows)for f in rows[0]['delta']},
            lost_contact=[x['seed']for x in rows if not x['held']])
        if k.startswith('lift_high'):
            eligible={r['seed']:r['height_mm']for r in rows if r['same_rules']}
            summary['kept_carry_mm']=eligible
            if k.endswith('155'):
                prior=report['lift_high_frames152']['kept_carry_mm']
                summary['old_minus_new_mm']={i:round(z-eligible[i],2)for i,z in prior.items()}
        if k.startswith('careful') or k.startswith('fast'):
            summary['pull_or_lift_changed']=sum(1 for r in rows if r['delta']['pull'] or r['delta']['lift'])
        report[k]=summary
        print(k,summary,flush=True)
    write(M/'versions156.json',report)
if __name__=='__main__':audit()
