"""Frozen cohort analysis. Input files come from read153, trace153, loss153 and cause153."""
import csv, json, sys
from pathlib import Path
from statistics import median as med,mean
from collections import Counter
from datetime import datetime,timezone,timedelta
labels='normal fast careful lift_high untagged fast_1.5 careful_1.5 lift_high_1.5 fast_2 careful_2 lift_high_2'.split()
def brief(d):
    return dict(n=len(d),median=round(med(d),4) if d else None,positive=sum(x>0 for x in d),negative=sum(x<0 for x in d))
def run(source,out):
    load=lambda name:json.loads((source/(name+'.json')).read_bytes())
    v,z,l,ctrl=map(load,('read153-44000','trace153','loss153','cause153'))
    xs=v['complete']; seen=set(v['seen']); assert xs==z['common']
    c={int(k):{int(i):x for i,x in a.items()}for k,a in v['rows'].items()}
    assert len(c)==len(labels)
    state=lambda k,i:z['cases'][f'{k}-{i}']
    first=lambda k,i:(z['traces'].get(f'{k}-{i}')or[{'reason':'none'}])[0]['reason']
    def delta(k,j,ids):
        return brief([c[k][i][j]-c[5][i][j] for i in ids if c[k][i]['ok'] and c[5][i]['ok'] and None not in (c[k][i][j],c[5][i][j])])
    unseen=[i for i in xs if i not in seen]
    report=dict(snapshot_CST=datetime.fromtimestamp(v['time'],timezone(timedelta(hours=8))).isoformat(),checkpoint=v['step'],
        matched=len(xs),style_demo=len(xs)-len(unseen),other_initial_scenes=len(unseen),groups={},checks={},perf={},causal={})
    for k,label in enumerate(labels,5):
        choice=c[k]; failed=[i for i in xs if not choice[i]['ok']]
        fields='steps approach_steps pick_near handle_near sustained_mm'.split()
        changes=lambda ids:{j:delta(k,j,ids) for j in fields}
        report['groups'][label]=dict(n=len(xs)-len(failed),steps=med([choice[i]['steps'] for i in xs if choice[i]['ok']]),
            off_style_demo=sum(choice[i]['ok']for i in unseen),diff=changes(xs),diff_other=changes(unseen),
            mean_failed_seconds=round(mean(choice[i]['seconds'] for i in failed),2) if failed else None,
            failure_first_flag=Counter(first(k,i)for i in failed),failed_with_accepted_point=sum(choice[i]['points']>0 for i in failed),
            both=Counter(str(int(c[5][i]['ok']))+str(int(choice[i]['ok'])) for i in xs),
            first50_jump=med(state(k,i)['jump']for i in xs),first50_max_tcp_mm=med(state(k,i)['vmax'] for i in xs),
            moved60=sum(state(k,i)['over6'] is not None for i in xs),failed_moved60=sum(state(k,i)['over6'] is not None for i in failed))
    for k in (6,7,8):
        d=z['checks'][str(k)]
        full=[i for i in xs if all(c[j][i]['ok']for j in [5,k,k+4,k+7])]
        report['checks'][labels[k-5]]=dict(same_input=len(d),excluded=sorted(set(xs)-set(map(int,d))),
            left_average_deg=med(row[0] for row in d.values()),max_residual=max(max(a[1:]) for a in d.values()),
            all_strengths_success={str(j):{f:delta(j,f,full)for f in ['steps','pick_near','handle_near','sustained_mm']}for j in (k,k+4,k+7)})
    b=v['batches']; matched=[c[k][i]for i in xs for k in c]
    durations=[x for x in matched if not x['ok']]
    report['perf']=dict(available=sum(v['sizes'].values()),total_batches=len(b),compared=sum(a[5]for a in b),
        compare_by_width=Counter(a[2]for a in b if a[5]),mismatch=sum(a[6]for a in b),
        direct4=sum(a[4]==4 and not a[5]for a in b),direct4_ms=med(a[7]for a in b if a[4]==4 and not a[5]),
        videos=sum(x['video'] for x in matched),decision_seconds=round(sum(x['cpu'] for x in matched),2),total_episode_seconds=round(sum(x['seconds'] for x in matched),2),
        failed_seconds=round(sum(x['seconds'] for x in durations),2),n_failed=len(durations),calls=sum(x['calls'] for x in matched))
    report['decisions']=dict(outcomes=Counter(x['outcome'] for events in z['traces'].values() for x in events),
       examples={key:z['traces'][key][:3]for key in ('5-306','5-53','13-65') if key in z['traces']},
       normal=z['counts']['5'])
    report['perf']['effective_rows']={j:dict(direct_or_shadow=[brief([x[7]for x in b if x[2]==j and x[5]==k])['median']for k in [0,1]])for j in (1,2,4)}
    focus={i for i in xs if not c[13][i]['ok'] and str(i) in z['checks']['6'] and state(13,i)['over6'] is not None}
    assert focus=={r['seed']for r in ctrl} and len(focus)==len(ctrl)
    report['causal']=dict(n=len(ctrl),max_replay_error=max(x['prefix_error'] for x in ctrl),
        first50={name:dict(over60=sum(x[name]['cross'] is not None for x in ctrl),median_mm=med(x[name]['max_mm'] for x in ctrl))
        for name in 'executed w1 w15 w175 w2 arm1 jaw1 left1'.split()})
    report['causal'].update(other_full_success={labels[k-5]:sum(c[k][i]['ok'] for i in focus) for k in (5,6,10,13)},
        first_flag=Counter(first(13,i) for i in focus),cases=sorted(focus))
    out.mkdir(exist_ok=True,parents=True)
    with (out/'by_seed153.csv').open('w',encoding='utf-8',newline='')as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['seed','style_demonstration',*labels,'fast2_first_alarm','fast2_first50_motion_mm','fast2_first_cross60'])
        for i in xs:w.writerow([i,int(i in seen),*[c[k][i]['steps']*(1 if c[k][i]['ok']else -1) for k in range(5,16)],first(13,i),state(13,i)['peak50'],state(13,i)['over6']])
    for name,info in (('stats153',report),('loss153',l),('cause153',ctrl)):
        (out/(name+'.json')).write_text(json.dumps(info,indent=1,allow_nan=False)+'\n',encoding='utf8')
    print(report['snapshot_CST'],report['perf'],report['causal'])
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
