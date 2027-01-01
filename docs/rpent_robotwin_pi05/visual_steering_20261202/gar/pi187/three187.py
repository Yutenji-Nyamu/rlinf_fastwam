"""One paired row per scene, never mix weights, user budgets or unreviewed agents."""
from pathlib import Path
import json,collections
load=lambda p:json.loads(p.read_bytes())
def summarize(rows,cap=10):
    a=collections.Counter()
    for row in rows:
        t,s,p,f,g,c=row[:6]
        a['count']+=1;a['pure']+=p;a['rules']+=f;a['astra']+=g
        a['rescues']+=int(g and not p);a['harms']+=int(p and not g)
        a['rules_only']+=int(f and not p and not g)
        a['unresolved']+=int(not(p or f or g));a['cap_reached']+=int(c==cap)
    assert a['astra']-a['pure']==a['rescues']-a['harms']
    return dict(a)
def compare(out,auto,normal,panel,rev):
    rows=[];issues=[]
    cap=12 if out.name.startswith('ten-') and out.name not in ('ten-mid-gar187-five-50000','ten-mid-gar187-five-100000') else 10
    for t,sub in enumerate(panel):
        for s in sub['seeds']:
            cube=out/f'{t}-{s}-pi'
            a=load(cube/'result.json')
            p,f=[load(d/str(t)/'5'/str(s)/'result.json')for d in (auto,normal)]
            assert p['checkpoint']==f['checkpoint']==a['revision']==rev and a['protocol']=='budget'+str(cap)
            assert p['seed']==f['seed']==a['seed']==s and a['t']==t
            assert p['text']==f['text'] and p['scenes']==f['scenes'] and p['complete'] and f['complete']
            assert p['channel']==f['channel']==5 and len(p['events'])==len(p['calls'])==(p['steps']+159)//160
            history=a['history']
            assert history[0]['noise']==p['calls'][0]['decision']['noise_seed']==f['calls'][0]['decision']['noise_seed']
            calls=a['calls'];turns=sum(h['version']==3 for h in history)
            ok=[int(r['success'])for r in (p,f,a)]
            rows.append([t,s,*ok,calls,turns])
            if not all(ok) or turns or calls==cap:
                issues.append(dict(t=t,seed=s,results=ok,calls=calls,segments_at_three=turns,
                    changed=[h['start']for h in history if h['commit']['status']in ('partial','edited')],
                    invalid=sum(len(h['commit']['rejected'])for h in history),
                    roles=sorted({g.get('role','unknown')for h in f['events']for g in h['request']['gar']['goals']})))
    assert len(set(tuple(r[:2])for r in rows))==len(rows)==240
    return dict(protocol='budget'+str(cap),sha256=rev,columns=['task','seed','pure','rules','astra','calls','third_reviews'],
        total=summarize(rows,cap),tasks=[summarize([r for r in rows if r[0]==t],cap)for t in range(5)],rows=rows,review=issues)
