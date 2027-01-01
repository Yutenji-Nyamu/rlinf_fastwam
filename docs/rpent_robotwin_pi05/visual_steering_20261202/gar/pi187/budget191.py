"""Pair each review with the autonomous and privileged runs, using outputs only."""
from pathlib import Path
from collections import Counter
import json,statistics
W=Path(__file__).resolve().parent
H=W.parents[1]/'handoff182'
T=H/'pi187'
V=H/'astra187/v2/serial187'
read=lambda f: json.loads(f.read_bytes())
def panel(k):
    root=T/f'mid{k}'
    base=V/f'ten-mid-gar187-five-{k}000'
    revision=read(root/'pinned.json')['sha256']
    rows=[]
    for item in read(T/'pure188/panel.json'):
        t,s=item['t'],item['s']
        pair=[read(root/source/str(t)/'5'/str(s)/'result.json')for source in ('autonomous','reaction')]
        assert all(r['complete'] and r['seed']==s and r['checkpoint']==revision for r in pair)
        auto,rules=[int(v['success']) for v in pair]
        row=dict(t=t,s=s,p=auto,f=rules)
        rows.append(row)
        d=base/f'{t}-{s}-pi'
        if not (d/'result.json').is_file():continue
        r=read(d/'result.json');hist=r['history'];last=hist[-1]
        assert r['revision']==revision and r['calls']==len(hist) and 0<len(hist)<=10
        assert hist[0]['noise']==pair[0]['calls'][0]['decision']['noise_seed']==pair[1]['calls'][0]['decision']['noise_seed']
        events=[z.get('asked',z['answer'])['decision'] for z in hist]
        ev=[z.get('executed',0)for z in hist]
        blocks=last.get('autonomous_tail',[])
        tail=sum(e['executed']for e in blocks)
        if k==100:assert sum(ev)+tail==r['steps']
        row.update(a=int(r['success']),n=len(hist),end=r['steps'],tail=tail,at=last['start'],last=events[-1],last_exec=ev[-1],
                   thirds=sum(z['version']==3 for z in hist),edits=events.count('edit'),
                   direct=sum(bool(z.get('direct')) for z in hist),asks=events.count('direct'),picks=events.count('pick'),
                   small=sum(0<v<60 for v in ev),recheck=sum(0<v<160 and events[i]=='accept' and sum(ev[:i+1])<r['steps']for i,v in enumerate(ev)),
                   tokens=sum(z['answer']['usage']['input_tokens'] for z in hist),out=sum(z['answer']['usage']['output_tokens'] for z in hist),
                   cached=sum(z['answer']['usage']['cached_input_tokens'] for z in hist),timeline=[(z['start'],a,n)for z,a,n in zip(hist,events,ev)])
    return rows
def tally(group):
    a=[r for r in group if 'a' in r]
    def count(*keys):return [sum(r[k] for r in a) for k in keys]
    return [len(a),*count('p','f','a','n'),sum(r['a'] and not r['p']for r in a),sum(r['p'] and not r['a']for r in a)]
def detailed(rows):
    rows=[r for r in rows if 'a'in r]
    return {name:tally([r for r in rows if fn(r)])for name,fn in {
        'all':lambda r:True,'low':lambda r:r['n']<=5,'middle':lambda r:6<=r['n']<=9,'cap':lambda r:r['n']==10,
        'third':lambda r:r['thirds']>0,'tail':lambda r:r['tail']>0,'long_tail':lambda r:r['tail']>160,
        'direct':lambda r:r['direct']>0,'many_direct':lambda r:r['direct']>=3,'failed_direct':lambda r:r['asks']>r['direct'],
        'only_recheck':lambda r:r['recheck'] and not (r['asks'] or r['edits'] or r['picks']),
        'short4':lambda r:r['small']>=4,'pick':lambda r:r['picks']>0}.items()}
def follow(k):
    z=read(T/f'mid{k}/result.json')['rows']
    return {r['name']:int(r['gain']>=.5) for r in z}
if __name__=='__main__':
    for k in (50,100):
        rows=panel(k)
        print(k,'local',sum(r['p']for r in rows),sum(r['f']for r in rows))
        print(k,'paired n,p,f,a,calls,rescue,harm',detailed(rows))
        print('tasks',[tally([r for r in rows if r['t']==t])for t in range(5)])
        print('cap',[tally([r for r in rows if r['t']==t and r.get('n')==10])for t in range(5)])
        print('real',[(key,sum(r.get(key,0)for r in rows))for key in ('asks','direct','tail','tokens','cached','out')])
    a,b=follow(50),follow(100)
    assert a.keys()==b.keys()
    print('follow newly passed',[i for i in a if b[i]>a[i]],'lost',[i for i in a if b[i]<a[i]])
