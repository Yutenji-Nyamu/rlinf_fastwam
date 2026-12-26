"""Merge each recovered policy failure once, supervise only from takeover, keep complete tapes."""
from select182 import *
def combine(lock=False):
    saved=A/'initial-study.json'
    if not saved.exists():write(saved,read(A/'study.json'))
    p=read(saved)
    refs={(r['t'],r['control'])for r in p['items']}
    ledger=[]
    for t,task in enumerate(tasks[1:],1):
        context=Counter()
        for row in read(A/'history182.json')[t-1]['records']:
            if row['outcome']=='success':continue
            i=row['seed']
            paths=[A/f/f'{t}-{i}.json'for f in ['field','splices','rotated']]
            reads=[read(x)for x in paths if x.is_file()]
            attempts=sum(len(x['tries'])for x in reads)
            context['failed']+=1;context['attempts']+=attempts
            r=next((x['row']for x in reads if x['row'] is not None),None)
            entry=dict(t=t,task=task,seed=i,category=row['outcome'],trials=attempts,done=bool(reads),admitted=bool(r))
            ledger.append(entry)
            if not r:continue
            meta=read(root(t,i)/'meta.json')
            assert r['style']=='recovery' and r['t']==t and i==r['i']==r['seed'] and meta['text']==r['text']
            assert r['success']and r['stable']and r['valid']and r['info_ok']and not meta['success']and meta['error']<1e-5
            k=r['cut'];assert 0<k<r['stop']==r['n']<=row['n']
            with np.load(trajectory(r))as z,np.load(root(t,i)/'reference.npz')as source:
                assert len(z['act'])==r['n']and np.array_equal(z['act'][:k],source['act'][:k])
                assert np.max(abs(z['w'][:k+1]-source['world'][:k+1]))<1e-5
                assert r['control']==hashlib.sha256(z['act'].tobytes()).hexdigest()
                assert (t,r['control'])not in refs
            refs.add((t,r['control']))
            context['restored']+=1;context[r['tag']]+=1
            context['starts']+=r['n']-k;context['frames']+=r['n']
            entry.update(key=r['key'],mode=r['mode'],cut=k,n=r['n'])
            p['items'].append(r)
        print(task,dict(context),flush=True)
        rep=p['report'][t-1]
        rep['actual']=context
        rep['episodes']+=context['restored']
        rep['roles']['recovery']+=context['restored']
        rep['n']+=context['frames']
        rep['starts']+=context['starts']
        rep['modes']=Counter(r['mode']for r in p['items']if r['t']==t)
    print('joint',len(p['items'])+804,'new frames',sum(x['n']for x in p['items']))
    if lock:
        assert len(ledger)==136 and all(x['done']for x in ledger)
        assert len(p['items'])==len({x['key']for x in p['items']})
        assert not (A/'recorded.json').exists()
        write(A/'actual182.json',ledger);write(A/'study.json',p)
if __name__=='__main__':combine('--merge'in sys.argv)
