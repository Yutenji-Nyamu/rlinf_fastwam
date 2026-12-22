"""Preserve the length and endpoints of each phase and bound extreme local speed ratios."""
from retime151 import *
from pace151 import fast
from settle151 import play

def limit(q,events,mode,lower=.4,upper=1.8):
    full=np.column_stack([q,np.arange(len(q))])
    control,spans=fast(full,events) if mode=='balanced' else remap(full,events,'careful')
    original=control[:,-1].copy()
    new=original.copy()
    for key in ('approach','pick','front','align'):
        l,r=spans[key]
        # Blend the original clock toward the linear clock just enough to meet the bounds.
        ratio=np.diff(original[l:r])
        slope=ratio.mean()
        assert lower<slope<upper
        weight=1.
        if ratio.min()<lower:weight=min(weight,(slope-lower)/(slope-ratio.min()))
        if ratio.max()>upper:weight=min(weight,(upper-slope)/(ratio.max()-slope))
        if weight<1:
            linear=np.linspace(original[l],original[r-1],r-l)
            new[l:r]=linear+weight*(original[l:r]-linear)
    v=np.diff(new)
    assert lower-1e-8<=v.min() and v.max()<=upper+1e-8
    actions=np.stack([np.interp(new,np.arange(len(q)),col)for col in q.T],1)
    for role,(a,b) in spans.items():
        assert np.array_equal(actions[[a,b-1]],control[[a,b-1],:-1])
        if role not in ('approach','pick','front','align'):
            assert np.array_equal(actions[a:b],control[a:b,:-1])
    return actions,spans,bool((abs(original-new)>1.e-9).any()),[round(x,4) for x in [min(v),max(v)]]

if __name__=='__main__':
    from cabinet_preview75 import api
    sim=api();v=np.load(H/'retimeinput151.npz')
    info=json.loads((H.parent/'train149a/mix143.json').read_bytes())['all']
    pairs=json.loads((H/'paired136.json').read_bytes())['rows']
    for row in pairs[int(sys.argv[2])::int(sys.argv[3])]:
        i=row['episode'];seed=row['seed'];out={'episode':i,'seed':seed}
        for mode in ('balanced','careful'):
            q,s,changed,bounds=limit(v[str(i)],info[i]['events'],mode)
            with contextlib.redirect_stdout(io.StringIO()):r=play(sim,seed,q,s)
            out[mode]={'changed':changed,'range':bounds,'test':r}
            gc.collect()
        (H/f'limits151-{i}.json').write_text(json.dumps(out))
        print(i,seed,out['balanced']['test'][:3],out['careful']['test'][:3],flush=True)
    os._exit(0)
