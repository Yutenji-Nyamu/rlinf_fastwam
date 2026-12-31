"""Report a paired run without exporting images, raw prompts, host data or raw model output."""
import numpy as np,json,sys,statistics,collections
from pathlib import Path
W=Path(__file__).resolve().parent
H=W.parents[1]/'handoff182';M=H/'pi187/mid50';V=H/'astra187/v2/serial187'
read=lambda f:json.loads(f.read_bytes())
def collect(tag):
    base={f"{t}-{s}-pi":row for row in read(M/'paired-report.json')['rows'] for t,s in [row[:2]]}
    block=V/('learn188-'+tag)
    ref=V/'contact188-6-18'
    out=[]
    for key in read(block/'keys.json'):
        dest=block/key
        if not (dest/'result.json').exists():continue
        row=read(dest/'result.json')
        t,s,p,f,old,c,*rest=base[key]
        assert row['revision']==read(M/'pinned.json')['sha256']
        assert row['t']==t and row['seed']==s and row['calls']==len(row['history'])
        prior=ref/key
        code='rescue' if old and not p else 'harm' if p and not old else 'rules' if f and not old else 'control' if old else 'triple'
        a=read(prior/'result.json') if (prior/'result.json').exists()else None
        versions=[bool(old), bool(a['success']) if a else None,bool(row['success'])]
        before=np.load(dest/'frame-000.npy')
        diff=float(np.max(abs(np.load(prior/'frame-000.npy')-before)))if a else None
        trace=[]
        for j,v in enumerate(row['history']):
            raw=v['asked']
            take=int(v.get('executed',0))
            tp=raw['decision']
            which=int(v.get('chosen',-1))
            if which>=0:
                assert np.array_equal(np.load(dest/f'applied-{j:03d}.npy'),np.load(dest/f"frame-{j+1-v['version']+which:03d}.npy"))
            trace.append(dict(start=v['start'],version=v['version'],decision=tp,goals=len(raw['edits']),chosen=which,until=raw['until'],direct=v.get('direct',0),
                              invalid=v.get('invalid'),executed=take,actual=v['commit']['status'],refused=len(v['commit']['rejected']),why=raw['note'][:140]))
        assert sum(i['executed']for i in trace)==row['steps']
        # Post-hoc simulator evidence only. Do not feed world coordinates to the policy.
        z=np.load(dest/'executed.npz')
        assert z['commands'].shape==(row['steps'],14)
        world=z['world']
        assert len(world)==row['steps']+1
        height=(world[:,:,2]-world[:1,:,2])*1000.
        def clean(a):return [round(float(d),1)if np.isfinite(d)else None for d in a]
        end_points=[h['start']+h['executed']for h in trace if h['executed']]
        hstats=dict(lifts=clean(height.max(0)),first160=clean(height[:161].max(0)),
           z_by_end=[(int(k),clean(height[k]))for k in end_points],
           plan_checks=sum('本次按以下接触' in read(dest/f'frame-{i:03d}.json')['plan'] for i in range(len(trace))))
        out.append(dict(t=t,s=s,physics=hstats,group=code,gar=bool(p),rule=bool(f),success=versions,calls=[c,a['calls'] if a else None,row['calls']],steps=row['steps'],raw_max_difference=diff,trace=trace))
    done=read(block/'done.json') if (block/'done.json').exists()else {}
    return dict(tag=tag,complete=bool(done),meta=done,cases=out)
def native():
    root=H/'pi187/pure188'
    rows=[]
    for d in sorted(root.glob('*-*/result.json')):
        r=read(d);h=r['history'];t=r['t']
        assert len(h)==r['calls'] and h[-1]['steps']==r['steps']
        if not r['success']:assert r['steps']>=[700,800,700,800,500][t]
        counts={k:sum(s['stats']['usage'][k]for s in h) for k in ['input_tokens','output_tokens','cached_input_tokens']}
        times=[sum(e[f]['seconds']for e in h) for f in ('receipt','stats')]
        types=collections.Counter(e['decision']['call']['tool'] for e in h)
        rows.append(dict(t=t,s=r['s'],success=r['success'],steps=r['steps'],calls=r['calls'],elapsed=round(r['elapsed_s'],2),tool_s=round(times[0],2),astra_s=round(times[1],2),
                         tokens=counts,tools=types,first160=sum(int(i['steps']<160) for i in h)+int(r['steps']>=160),zero_progress=sum(e['steps']==p for e,p in zip(h,[0]+[x['steps']for x in h[:-1]]))))
    return rows
if __name__=='__main__':
    tag=sys.argv[1]
    print(json.dumps(native() if tag=='native' else collect(tag),ensure_ascii=False))
