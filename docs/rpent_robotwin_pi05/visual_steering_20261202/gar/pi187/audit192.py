"""Matched post-hoc analysis. No teacher label or phase classification is used by the policy."""
from pathlib import Path
import numpy as np,sys,json,statistics,collections
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'recover187'))
from failuremap186 import diagnose
import budget191 as b
read=b.read
P=b.T/'prompt192'
F=b.T/'mid100';D=b.V/'ten-mid-gar187-five-100000'
def write(f,r):
    tmp=f.with_suffix('.part')
    tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    tmp.replace(f)
def physical(path,t,ok):
    with np.load(path)as bank:
        q,w=bank['states'],bank['world']
    detail,stage=diagnose(t,w,q)
    height=1000*(w[:,:2 if t>=3 else 1,2]-w[0,:2 if t>=3 else 1,2])
    low=np.flatnonzero(height.min(1)<-100)
    drop=int(low[0])if low.size else None
    if ok:stage='pass'
    elif height[-1].min()<-100:stage='below_table'
    return dict(stage=stage,drop=drop,peak=detail['peak_mm'][:2],flags=detail['flags'])
def vote(d,t,s,rev):
    r=read(d/'result.json')
    assert r['revision']==rev and (r['t'],r['seed'])==(t,s)
    h=r['history']
    plan=[[i['start'],i['asked']['decision'],i.get('executed',0)]for i in h]
    assert len(h)==r['calls'] and r['steps']==sum(k[2]for k in plan)+sum(x['executed']for x in h[-1].get('autonomous_tail',[]))
    a=physical(d/'executed.npz',t,r['success'])
    return dict(success=int(r['success']),steps=r['steps'],calls=r['calls'],tail=sum(x['executed']for x in h[-1].get('autonomous_tail',[])),plan=plan,**a)
def load_rows():
    rev=read(F/'done.json')['sha256']
    base=read(W/'priority191/physics-audit.json')
    data=[]
    assert len(base)==240
    for item in base:
        t=item['t'];s=item['s'];key=f'{t}-{s}-pi'
        a=vote(D/key,t,s,rev)
        assert a['success']==item['a'] and item['base_error']==0
        row=dict(task=t,seed=s,mode=item['mode'],original=a)
        for part in ['autonomous','reaction']:
            folder=F/f'{part}/{t}/5/{s}'
            score=read(folder/'result.json')
            assert score['checkpoint']==rev and score['seed']==s
            row[part]=physical(folder/'tape.npz',t,score['success'])['stage']
            if part=='reaction':
                row['interventions']=[[v['start'],v['end'],[k['role']for k in v['decision']['gar']['goals']]]for v in score['calls']]
        nat=b.T/f'pure188/{t}-{s}/result.json'
        if nat.is_file():
            n=read(nat)
            row['native']=[int(n['success']),n['calls'],n['steps']]
        for label in ('brief','refine','anchor','repeat','production','pivot'):
            path=b.V/('learn188-dev192-'+label)/key
            if (path/'result.json').exists():
                assert np.array_equal(np.load(path/'frame-000.npy'),np.load(D/key/'frame-000.npy'))
                row[label]=vote(path,t,s,rev)
                if (path/'sight-000.json').exists():row[label]['measurement']=read(path/'sight-000.json')
        data.append(row)
    return data
def summarize(d):
    for k in ('brief','refine','anchor','repeat','production','pivot'):
        subset=[r for r in d if k in r]
        if not subset:continue
        def tab(rows):
            return [len(rows),sum(a['original']['success']for a in rows),sum(a[k]['success'] for a in rows),sum(a['original']['calls']for a in rows),sum(a[k]['calls']for a in rows)]
        print(k,tab(subset),'task',[tab([a for a in subset if a['task']==t])for t in range(5)])
        print('cap',collections.Counter((r[k]['calls'],r[k]['success'])for r in subset if r[k]['calls']>9))
        print('flipped',[(r['task'],r['seed'],r[k]['stage'])for r in subset if r['original']['success'] and not r[k]['success']])
        print('remaining',[(r['task'],r['seed'],r[k]['stage'])for r in subset if r['mode']=='rules'and not r[k]['success']])
def direct():
    bank=read(b.T/'pure188/order191.json')
    data=[]
    for f in (b.T/'pure188').glob('*/result.json'):
        row=read(f)
        if [row['t'],row['s']]not in bank['old']:data.append(row)
    calls=[h for r in data for h in r['history']]
    times=[json.loads(line)for line in (b.T/'pure188/progress191.jsonl').read_text().splitlines()]
    stop=read(P/'phase.json')['stamp']
    if (P/'pure-fixed.json').exists():return read(P/'pure-fixed.json')
    used=[r for r in times if bank['at']<=r['at']<stop]
    baseline=dict(episodes=len(data),span_s=round(used[-1]['at']-bank['at'],2),success=sum(r['success']for r in data),
         seconds_model=round(sum(c['stats']['seconds']for c in calls),2),seconds_tools=round(sum(c['receipt']['seconds']for c in calls),2),
         steps=sum(r['steps']for r in data),calls=len(calls))
    steady=[r['gpu']for r in used if r['active']>=16 and r['at']>bank['at']+180 and 'gpu'in r]
    if steady:
        baseline['gpus']={g:[max(r[g][0]for r in steady),round(statistics.mean(r[g][1]for r in steady),2)]for g in ('5','6')}
    baseline['tools']={}
    for tool in sorted({a['receipt']['tool']for a in calls}):
        use=[a['receipt']['seconds']for a in calls if a['receipt']['tool']==tool]
        baseline['tools'][tool]=[len(use),round(sum(use),1),round(statistics.median(use),3)]
    write(P/'pure-fixed.json',baseline)
    return baseline
if __name__=='__main__':
    if 'native' in sys.argv:print(direct())
    else:
        data=load_rows()
        write(P/'audit.json',data)
        summarize(data)
