"""Summarize completed 192-scene groups, checking seed identities and recorded outcomes."""
import json,statistics as st,re
from switch155 import G,M,read,write
S=G/'style-selection152'
def scan():
    out=[];times={};cases={};seeds=set()
    for group,base,n,name in [('old',S,19,''),('extension',S/'extension154',19,'extended'),('careful',S/'careful155',3,'careful'),('A',G/'one-selection149a',19,'ab-one-selection149a')]:
        assert read(base/'overall.json')['episodes']==192*n
        if name:
            ticks=[json.loads(l)for l in (G/'handoff155'/(name+'.jsonl')).read_text().splitlines() if l.strip()]
            wall=ticks[-1][0]-ticks[0][0]
            times[group]=dict(n=n,samples=len(ticks),wall_seconds=round(wall,2),group_seconds=round(wall/n,2),
                        free_ram_min_gib=round(min(x[1]for x in ticks)/1024,1),
                        vram_median_gib=[round(st.median(x[i][0]for x in ticks)/1024,2)for i in (2,3)],
                        vram_peak_gib=[round(max(x[i][0]for x in ticks)/1024,2)for i in (2,3)],
                        active_mean=[round(st.mean(x[i][1]for x in ticks),1)for i in (2,3)])
        files=sorted(base.glob('rollouts/*/formal/A/verified.json'))
        assert len(files)==n
        for q in files:
            r=read(q)
            tag=q.parents[2].name
            ck=int(re.search(r'-(\d{5})-',tag).group(1))
            if group=='A':
                style='reactive' if '-reactive-' in tag else 'legacy' if '-legacy-planner-' in tag else tag.split('-')[3]
                scale=None
            elif group=='careful':
                style='careful';scale=int(tag.split('-')[1][3:])
            else:
                k=int(tag.split('-')[0][5:])
                style={5:'normal',9:'untagged'}.get(k,['fast','careful','lift_high'][((k-6)if k<9 else (k-10))%3])
                scale=0 if k==9 else 1 if k<9 else 1.5 if k<=12 else 2
            key=f'{group}-{ck}-{style}-{scale}'
            assert key not in cases
            vv={};secs=[]
            for f in q.parent.glob('seed-*/result.json'):
                a=read(f)
                assert a['seed'] not in vv
                vv[a['seed']]=a['steps'] if a['native_success'] else -a['steps']
                secs.append((a['seconds'],a['native_success']))
                assert (f.parent/'executed142.npz').stat().st_size>0 and (f.parent/'review142.mp4').stat().st_size>0
            if not seeds:seeds=set(vv)
            assert set(vv)==seeds and len(vv)==192 and sum(i>0 for i in vv.values())==r['success']
            cases[key]=vv
            out.append(dict(key=key,group=group,step=ck,style=style,cfg=scale,success=r['success'],
                  median=st.median(x for x in vv.values()if x>0),failed=sorted(i for i,x in vv.items()if x<0),
                  degraded=r.get('reaction',{}).get('degraded',False),
                  failure_time_pct=round(100*sum(t for t,w in secs if not w)/sum(t for t,w in secs),1)))
    for r in out:
        a=cases[r['key']]
        group='old' if r['group']=='careful'else r['group']
        ref=group+'-'+str(r['step'])+('-k0-None'if group=='A'else'-normal-1')
        b=cases[ref]
        dif=[a[s]-b[s] for s in seeds if min(a[s],b[s])>0]
        r.update(reference=ref,saved=sorted(i for i in seeds if a[i]>0>b[i]),lost=sorted(i for i in seeds if b[i]>0>a[i]),
               paired=len(dif),faster=sum(v<0 for v in dif),delta=st.median(dif))
    assert sum(r['style']=='reactive'for r in out)==3 and sum(r['style']=='legacy'for r in out)==1
    assert len(cases)==60
    return dict(records=out,profiles=times,seeds=sorted(seeds),steps={k:[v[s]for s in sorted(seeds)]for k,v in cases.items()},
           schema="steps indexed by seeds. Positive = native success. Negative = failure after abs(value) actions.")
if __name__=='__main__':
    x=scan()
    write(M/'matrix162.json',x)
    print(len(x['records']),x['profiles'],flush=True)
