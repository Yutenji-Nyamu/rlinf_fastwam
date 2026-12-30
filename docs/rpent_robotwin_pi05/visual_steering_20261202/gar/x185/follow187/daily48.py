"""Frozen 48-group diagnostic from 778. Selection runs before loading either model's answers."""
from pathlib import Path
import collections,hashlib,json,sys
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent))
def h(text):
    return hashlib.sha256(('GAR187-v1:'+text).encode()).hexdigest()
def choose(meta):
    assert len(meta)==778 and len({r['name']for r in meta})==778
    stages=collections.defaultdict(list)
    for r in meta:stages[r['stage']].append(r)
    capacity={}
    for t,n in enumerate((12,9,9,9,9)):
        pop={k:len(v)for k,v in stages.items()if k.startswith(f'{t}-')}
        size=sum(pop.values())
        need={k:1 for k in pop}
        for _ in range(n-sum(need.values())):
            k=max(pop,key=lambda k:(pop[k]*n-need[k]*size,h(k)))
            need[k]+=1
        capacity.update(need)
    assert len(capacity)==39 and sum(capacity.values())==48
    # First serve the tightest stage, then pick the next unseen scene by a fixed hash.
    seen=set()
    chosen=[]
    for label in sorted(stages,key=lambda x:(len(stages[x])/capacity[x],h(x))):
        for j in range(capacity[label]):
            pick=min((r for r in stages[label] if (label[0],r['seed'])not in seen),key=lambda r:h(r['name']))
            chosen.append(pick)
            seen.add((label[0],pick['seed']))
    assert len(chosen)==len(seen)==48
    rows=sorted(chosen,key=lambda v:(v['stage'],v['name']))
    return dict(version='GAR187-v1',source_groups=778,source_stages=39,quota=[12,9,9,9,9],
                selected=rows,outputs_ends=96,outputs_full_levels=sum(q['branches']+1 for q in rows),
                digest=h('|'.join(q['name']for q in rows)))
def write(name,v):
    (folder/(name+'.json')).write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n',encoding='utf8')
def freeze():
    from evalfollow import cases
    meta=[]
    for ref,j,arm,rgb,q,paths in cases('joint'):
        entry={k:ref[k]for k in ('stage','name','seed','slot','clock','col')}
        meta.append(dict(entry,branches=len(paths)))
    panel=choose(meta)
    f=folder/'daily48.json'
    if f.exists():assert json.loads(f.read_bytes())==panel,'panel drift'
    else:write('daily48',panel)
    return panel
def summarize(rows):
    out={}
    for key,unit,min_gap in [('position','mm',10),('local','mm',10),('order','mm',10),('rotation','deg',5)]:
        group=[r for r in rows if r[unit]['gap']>=min_gap]
        if key in ('local','order'):group=[r for r in group if ('order' in r['stage'])==(key=='order')]
        out[key]=dict(n=len(group),**{k:sum(r[unit][k]>=.5 for r in group)for k in ('pi','x')})
    return out
def score(panel):
    from exposure import D,FK,cases,read
    from evalfollow import metrics,decode
    import numpy as np
    fk=FK()
    selected={r['name']for r in panel['selected']}
    rows=[]
    with np.load(D.parents[2]/'joint/follow/180000.npz') as pi, np.load(D/'eval/step-050000/follow/raw.npz') as x:
        assert len(pi.files)==len(x.files)==3215
        for ref,j,arm,rgb,q,paths in cases('joint'):
            truth={k:fk.ee(v)for k,v in paths.items()}
            name=ref['name']
            keys={int(k):name+'-'+str(k)for k in paths if k in (0,1)}
            raw_pi={k:fk.ee(pi[f])for k,f in keys.items()}
            raw_x={k:decode(x[f][None]).reshape(160,16)for k,f in keys.items()}
            a,b=[metrics(ref,j,truth,z)['hand'] for z in (raw_pi,raw_x)]
            v={'name':name,'stage':ref['stage']}
            for unit in ('mm','deg'):
                v[unit]=dict(gap=a[unit]['target_gap'],pi=a[unit]['target_gain'],x=b[unit]['target_gain'])
            rows.append(v)
    short=[r for r in rows if r['name']in selected]
    assert len(rows)==778 and len(short)==48
    def report(group):
        return dict(all=summarize(group),by_task={t:summarize([r for r in group if int(r['stage'][0])==t]) for t in range(5)})
    fields=read(D/'isolated-fields/50000-final/summary.json')
    doc=dict(selection_digest=panel['digest'],models=['pi182-180k','X186-50k'],full=report(rows),daily=report(short),rows=short,
             separate_X_fields=fields['groups']['all'] if fields else None)
    write('daily48_results',doc)
    print('done',panel['digest'],doc['full']['all'],doc['daily']['all'])
if __name__=='__main__':
    panel=freeze()
    print('fixed',panel['digest'],panel['outputs_full_levels'],flush=True)
    score(panel)
