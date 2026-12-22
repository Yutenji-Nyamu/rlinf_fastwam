"""Faster but with extra approach time. Keep every arm and jaw synchronized."""
from retime151 import *
from settle151 import play
def fast(q,events):
    changes={}
    for early,late in [('approach','pick'),('front','align')]:
        start,stop=events[early]
        save=round((stop-start+1)*.30)
        changes[early]=-save
        changes[late]=round(save/3)
    spans={};track=[];last=0
    for key,(a,b)in sorted(events.items(),key=lambda v:v[1][0]):
        lo=a-1;track.extend(range(last,lo))
        n=b-lo;k=n+changes.get(key,0)
        spans[key]=(len(track),len(track)+k)
        if n==k:track.extend(range(lo,b))
        else:
            u=np.arange(k)/(k-1)
            track.extend(lo+(n-1)*u-(n-k)*np.sin(2*np.pi*u)/(2*np.pi))
        last=b
    track.extend(range(last,len(q)));assert min(np.diff(track))>0
    a=np.stack([np.interp(track,np.arange(len(q)),col)for col in q.T],1)
    for key in ('close','grab','pull','lift','across','place','release'):
        l,r=events[key];s,e=spans[key]
        assert np.array_equal(q[l-1:r],a[s:e])
    return a,spans
if __name__=='__main__':
    from cabinet_preview75 import api
    sim=api();data=np.load(H/'retimeinput151.npz')
    info=json.loads((H.parent/'train149a/mix143.json').read_bytes())['all']
    pairs=json.loads((H/'paired136.json').read_bytes())['rows']
    for row in pairs[::-1][int(sys.argv[2])::int(sys.argv[3])]:
        i=row['episode'];seed=row['seed'];out={'episode':i,'seed':seed}
        q,s=fast(data[str(i)],info[i]['events'])
        with contextlib.redirect_stdout(io.StringIO()):out['balanced']=play(sim,seed,q,s)
        print(i,seed,out['balanced'][:3],flush=True)
        (H/f'pace151-{i}.json').write_text(json.dumps(out))
        gc.collect()
    os._exit(0)
