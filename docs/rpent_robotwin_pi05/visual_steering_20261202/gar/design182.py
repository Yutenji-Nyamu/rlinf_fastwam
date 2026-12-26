"""Replay-based data audit for the four additions. Keep seed-aligned baseline comparisons."""
from select182 import *
import statistics
def first(w,k):
    j=np.flatnonzero(w[:,k,2]>w[0,k,2]+.035)
    assert j.size>0
    return int(j[0])
def lead(q):
    l,r=[int(np.flatnonzero(q[:,j]<.2)[-1])for j in(6,13)]
    return l-r
def audit():
    old=read(A/'study.json')
    lens=defaultdict(dict)
    for t in range(1,5):
        for i in range(50):
            lens[t][i]=read(root(t,i)/'test.json')['n']
    out=[]
    for t in range(1,5):
        rows=[r for r in old['items'] if r['t']==t]
        groups=[r for r in old['groups'] if r['group'].startswith(str(t)+'-')]
        def num(x):
            if not x:return None
            return [round(float(i),2)for i in np.percentile(x,[0,50,100])]
        rec=dict(t=t,official=50,official_steps=sum(read(root(t,i)/'meta.json')['n']for i in range(50)),
            physical_sources=len(set(r['i']for r in rows)),counts=Counter(r['style']for r in rows),
            stable=len(rows),steps=sum(r['n']for r in rows),usable=sum(r['n']-r['cut']for r in rows),
            paired=Counter(x['mode']for x in groups),
            target_spread_deg={key:num([x['deg']for x in groups if x['mode']==key])for key in sorted({x['mode']for x in groups})},
            order_examples=[])
        for mode in ('fast','careful'):
            rec[mode+'_delta']=num([r['n']-lens[t][r['i']]for r in rows if r['style']==mode])
        rec['lift_delta_mm']=num([r['dz_mm']for r in rows if r['style']=='lift_high'])
        rec['recovery_return']=Counter(r['mode']for r in rows if r['style']=='recovery')
        entries={r['key']:r for r in rows}
        for g in groups:
            if g['mode']!='order':continue
            a,b=[entries[key]for key in g['keys']]
            result=dict(seed=a['seed'],common=a['common'],goal=a['goal'])
            for row in (a,b):
                with np.load(trajectory(row))as y:
                    if t==3:result[row['mode']]=lead(y['q'])
                    if t==4:result[row['mode']]=first(y['w'],0)-first(y['w'],1)
            rec['order_examples'].append(result)
        if t in (3,4):
            key1,key2=('original_order','reverse')if t==3 else('scanner_first','tea_first')
            z=rec['order_examples']
            rec['order_effect']=dict(before=num([u[key1]for u in z]),after=num([u[key2]for u in z]),
                sign_change=sum(u[key1]<0<u[key2]for u in z),pairs=len(z))
        out.append(rec)
        print(tasks[t],*[rec[k]for k in ('stable','fast_delta','careful_delta','lift_delta_mm')],rec.get('order_effect'),flush=True)
    write(A/'design182.json',dict(report=out,total_extra=sum(r['stable']for r in out),original=200,
          projected_episodes=604+200+sum(r['stable']for r in out),
          projected_starts=140578+sum(r['official_steps']+r['usable']for r in out)))
if __name__=='__main__':audit()
