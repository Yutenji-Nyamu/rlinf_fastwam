"""Measure *actual* execution. Pair within checkpoint and seed; keep failures in headline rate."""
from pathlib import Path
import numpy as np,json,collections,os
def sample(path):
    meta=json.loads((path/'result.json').read_bytes())
    with np.load(path/'executed142.npz') as z:
        r=measure(z['issued14'],z['object_xyz'],z['left_tcp_xyz'],z['right_tcp_xyz'],z['handle_xyz'])
    assert r['steps']==meta['steps']
    return dict(seed=meta['seed'],ok=meta['native_success'],calls=meta['calls'],**r)
def measure(a,obj,left,right,handle):
    def before_close(j,x,y):
        # Last uninterrupted encounter up to the first closing command. Never count later retries as caution.
        i=np.flatnonzero(a[:,j]<.5)
        if not len(i):return None,None,None
        cut=int(i[0])+1
        d=np.linalg.norm(x[:cut]-y[:cut],axis=1)
        away=np.flatnonzero(d>.1)
        near=cut-(int(away[-1])+1 if len(away) else 0)
        if not near:return None,None,None
        v=np.linalg.norm(np.diff(x[:cut],axis=0),axis=1)*1000
        free=v[d[1:]>.1]
        return near,round(float(np.median(free)),4) if len(free) else None,cut-near
    lt,lv,enter=before_close(6,left,obj);rt,rv,_=before_close(13,right,handle)
    z=(obj[:,2]-obj[0,2])*1000
    return dict(steps=len(a),pick_near=lt,approach_steps=enter,handle_near=rt,approach_mm=lv,peak_mm=round(float(z.max()),3),
        sustained_mm=round(float(np.sort(z)[-min(10,len(z))]),3))
def paired(rows,base):
    outcomes=collections.Counter()
    values=collections.defaultdict(list)
    for k,v in rows.items():
        if k not in base:continue
        a=base[k]
        outcomes[str(int(a['ok']))+str(int(v['ok']))]+=1
        if not (a['ok'] and v['ok']):continue
        for key in ('steps','approach_steps','pick_near','handle_near','approach_mm','sustained_mm','peak_mm'):
            if v[key] is not None and a[key] is not None:values[key].append(v[key]-a[key])
    return dict(count=len(rows),success=sum(i['ok'] for i in rows.values()),pairs=outcomes,
        delta={k:dict(n=len(x),median=float(np.median(x)),positive=sum(t>0 for t in x),negative=sum(t<0 for t in x))for k,x in values.items()})
def widths(root):
    count=collections.Counter()
    times=collections.defaultdict(list)
    for f in root.glob('batches-g*.jsonl'):
        for line in f.read_bytes().splitlines():
            row=json.loads(line)
            reqs=row['requests']
            if not reqs:continue
            audit=reqs[0]['gar_audit']
            key='compare' if audit.get('shadow4') else str(audit.get('network_rows',16))
            count[key]+=1
            if audit.get('width_match') is False:count['mismatch']+=1
            if 'seconds' in row:
                times[key].append(float(row['seconds']))
    return dict(batches=count,median_ms={k:round(float(np.median(v)*1000),2)for k,v in times.items()})
def same_start(root,other):
    def head(p):
        with (p/'chunks.jsonl').open() as f:return json.loads(next(f))
    a,b=head(root),head(other)
    if a['start']!=0 or b['start']!=0:return 'start'
    if a['instruction']!=b['instruction'] or a['noise_seed']!=b['noise_seed']:return 'context'
    if a['gar']['goals']!=b['gar']['goals']:return 'goals'
    with np.load(root/'input-0000.npz')as x,np.load(other/'input-0000.npz')as y:
        for k in ('model_head','wrists','state'):
            if not np.array_equal(x[k],y[k]):return k
        left,right=[v['actions'][:50,:14].astype(np.float64)for v in (x,y)]
    if left.shape!=right.shape or left.shape!=(50,14):return 'length'
    return left,right

def first_response(folder,specs,seeds):
    # At the first decision the state is still comparable. Measure later behavior via paired() instead.
    from collections import Counter
    rs={int(k):folder/'rollouts'/s['label']/'formal/A' for k,s in specs.items()}
    out={}
    for ch in (6,7,8):
        if ch not in rs:continue
        skipped=Counter();diffs=[]
        for seed in seeds:
            path=lambda k:rs[k]/('seed-'+str(seed))
            base=same_start(path(5),path(ch))
            if isinstance(base,str):skipped[base]+=1;continue
            normal,styled=base
            row={'seed':int(seed),'left_mean_deg':round(float(np.abs(np.rad2deg((styled-normal)[:,:6])).mean()),6)}
            if ch+4 in rs and ch+7 in rs:
                pairs=[same_start(path(ch),path(i))for i in (ch+4,ch+7)]
                if not any(isinstance(x,str) for x in pairs):
                    mid,high=[x[1]for x in pairs]
                    row.update(mid_change_deg=round(float(np.abs(np.rad2deg((mid-styled)[:,:6])).mean()),6),
                               high_change_deg=round(float(np.abs(np.rad2deg((high-styled)[:,:6])).mean()),6),
                               cfg_linear_max=float(np.abs(high-2*mid+styled).max()))
                else:skipped['cfg']+=1
            diffs.append(row)
        out[ch]=dict(matched=len(diffs),skipped=skipped,rows=diffs)
    return out

def style_seeds():
    root=Path(__file__).resolve().parent
    if (root/'frames152/manifest.json').exists():
        return {int(r['seed']) for r in json.loads((root/'frames152/manifest.json').read_bytes()) if r['style']=='fast'}
    return {int(r['seed']) for r in json.loads((root/'design152.json').read_bytes())['fast']}

def breakdown(rows,normal,seen):
    # The remaining group may still contain normal or recovery examples; it has no style variant.
    return {key:paired({k:v for k,v in rows.items() if (int(k) in seen)==test},normal)
            for key,test in [('style_demonstrated',True),('no_style_demo',False)]}

def evaluate(folder,specs):
    rows={}
    seen=style_seeds()
    scores=[]
    for channel,s in specs.items():
        root=folder/'rollouts'/s['label']/'formal/A'
        data=[sample(p.parent) for p in sorted(root.glob('seed-*/result.json'))if (p.parent/'executed142.npz').exists()]
        rows[int(channel)]={r['seed']:r for r in data}
        if int(channel)!=5:assert rows[int(channel)].keys()==rows[5].keys()
        scores.append(dict(channel=int(channel),style=s['style'],cfg=s['cfg'],width=widths(root),by_style_demo=breakdown(rows[int(channel)],rows[5],seen),**paired(rows[int(channel)],rows[5])))
    return dict(scores=scores,episodes=rows,first_window=first_response(folder,specs,rows[5]))
if __name__=='__main__':
    m=Path(__file__).resolve().parent
    if (m.parent/'handoff152').is_dir():
        sm=max((m.parent/'handoff152').glob('smoke-*'))
        root=next(sm.glob("runtime-*/styles.json"))
        current=evaluate(sm,json.loads(root.read_bytes()))
        print(json.dumps(current['first_window']),flush=True)
        assert sum(r['count']for r in current['scores'])==8
        assert sum(r['width']['batches']['16']for r in current['scores'])>0
        print([r['width']for r in current['scores']])
    d,=(m.parent/'one-selection149front').glob('rollouts/*/formal/A')
    a=[sample(p.parent)for p in sorted(d.glob('seed-*/result.json'))]
    g={v['seed']:v for v in a}
    subs=breakdown(g,g,style_seeds())
    print('subgroups',[(k,a['count'],a['success'])for k,a in subs.items()])
    assert [a['count']for a in subs.values()]==[34,158]
    s=paired(g,g);assert s['count']==192 and s['success']==187 and all(v['median']==0 for v in s['delta'].values())
    print(json.dumps(s),flush=True)
