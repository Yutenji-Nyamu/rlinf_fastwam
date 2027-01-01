"""Read the paired comparisons, including the final two small cohorts, without a model call."""
import sys,json,zipfile,base64
from collections import Counter

def collect(tag):
    import audit192 as au
    import trial192 as tr
    home=tr.folder(tag)
    keys=au.read(home/'keys.json')
    assert set(keys)==set(tr.sets(tag)) and (home/'done.json').exists()
    out={}
    with zipfile.ZipFile(tr.V/('views-'+tag+'.zip'),'w')as z:
        for k in keys:
            t,s=map(int,k.split('-')[:2])
            path=home/k
            assert au.np.array_equal(au.np.load(path/'frame-000.npy'),au.np.load(tr.D/k/'frame-000.npy'))
            row=au.vote(path,t,s,tr.rev)
            hs=au.read(path/'result.json')['history']
            if (path/'sight-000.json').exists():row['measurement']=au.read(path/'sight-000.json')
            row.update(notes=[h['asked']['note'] for h in hs],edits=[len(h['asked'].get('edits') or []) for h in hs],
                       after10=hs[10]['start'] if len(hs)>10 else None)
            out[k]=row
            for j in range(len(hs)):
                if (t,s)not in [(0,53),(2,160),(4,942),(3,75)] and j not in (0,1,len(hs)-1):continue
                views=au.read(path/f'frame-{j:03d}.json')['images']
                assert len(views)==4
                for a,data in enumerate(views):
                    pic=base64.b64decode(data,validate=True)
                    assert pic.startswith(b'\x89PNG')
                    z.writestr(f'{tag}/{k}/{j}-{a}.png',pic)
    au.write(tr.V/f'ledger-{tag}.json',out)
    print(tag,len(out),sum(i['success']for i in out.values()),sum(i['calls']for i in out.values()))

def matched(r):
    # Select only by task. Where there are two cohorts, they are disjoint.
    t=r['task']
    v=['brief','brief','repeat','refine','brief'][t]
    if v not in r and t==2:v='production'
    if v not in r and t==3:v='repeat'
    return r[v]

def fixed(rows):
    counts=Counter()
    for r in rows:
        if 'brief' not in r:continue
        t=r['task']
        a=r['original'];b=matched(r)
        counts[(t,'all')]+=1
        for key,x in [('old',a),('new',b)]:
            counts[(t,key)]+=x['success']
            counts[(t,key+'Calls')]+=x['calls']
        counts[(t,'rescued')]+=int(b['success'] and not a['success'])
        counts[(t,'lost')]+=int(a['success'] and not b['success'])
    assert sum(counts[(t,'all')] for t in range(5))==64
    return [[counts[(t,k)] for k in ('all','old','new','oldCalls','newCalls','rescued','lost')] for t in range(5)]
if __name__=='__main__':
    for tag in sys.argv[1:]:
        assert tag in ('production','pivot')
        collect(tag)
