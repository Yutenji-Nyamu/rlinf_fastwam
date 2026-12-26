"""Reorder repeated views only within a fixed (episode, role, focus flag). Keep every selected window."""
import numpy as np,hashlib
def divisions(n,parts):
    assert n%500==0
    return np.rint(np.linspace(0,n//500,parts+1)).astype('i4')*500
def reorder(draw,width,parts,rounds):
    ids,task,role,seq,emphasis=draw
    rng=np.random.default_rng(142182)
    lim=divisions(len(ids)//width,parts)*width
    channel=(seq+2)*1000+task*100+role*10+emphasis
    assert emphasis.max()<10 and role.max()<10 and task.max()<10
    span=parts//rounds
    assert span*rounds==parts
    result=np.empty_like(ids)
    for j in range(rounds):
        lo,hi=lim[j*span],lim[(j+1)*span]
        keys=channel[lo:hi];frames=ids[lo:hi]
        dst=np.argsort(keys,kind='stable')
        src=np.lexsort((rng.random(int(ids.max())+1,dtype='f')[frames],keys))
        result[lo:hi][dst]=frames[src]
        assert np.array_equal(keys[src],keys[dst])
        for k in range(j*span,(j+1)*span):
            a,b=lim[k],lim[k+1]
            batch=(result[a:b],channel[a:b])
            origin=np.argsort(batch[1],kind='stable')
            perm=np.lexsort((rng.random(b-a,dtype='f'),batch[1]))
            assert np.array_equal(batch[1][perm],batch[1][origin])
            batch[0][origin]=batch[0][perm]
        assert np.array_equal(np.sort(result[lo:hi]),np.sort(ids[lo:hi]))
    return result,lim//width
def report(draw,width,result,limits,valid):
    src=draw[0];n=len(src)
    edges=limits*width
    sizes=[len(np.unique(result[a:b]))for a,b in zip(edges,edges[1:])]
    mean=[valid[result[a:b]].mean()-valid[src[a:b]].mean()for a,b in zip(edges,edges[1:])]
    # Same key twice in one global batch. It is measured for the original stream as well.
    duplicate=int((np.diff(np.sort(result.reshape(-1,width),axis=-1),axis=1)==0).sum())
    return dict(slots=sum(sizes),max_gib=round(max(sizes)*20987940/2**30,1),peak_mean_change=round(max(map(abs,mean)),3),
       step_dups=duplicate,duplicate_pct=round(100*duplicate/n,4),bounds=limits.astype(int).tolist(),
       sha256=hashlib.sha256(result.tobytes()).hexdigest(),retained=n,
       keys=int(len(np.unique(result))),mean_valid=round(float(valid[result].mean()),3))
def compare():
    import tempfile,sys
    from pool182 import A,Path,NEW,BASE,read,write,G,build,event_catalog,drawing
    sys.path.insert(0,str(G/'train174-32-12'))
    sys.path.append(str(G.parents[2]/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'))
    for mode,choices in [('joint',[(6,1),(8,2),(9,3),(10,2)]),('single',[(4,1),(5,1),(6,1),(8,2),(10,2),(12,3)])]:
        with tempfile.TemporaryDirectory(dir=A)as tmp:
            dst=Path(tmp)
            info=build(dst,mode,None)
            if mode=='joint':
                for r in read(A/'study.json')['items']:
                    info.append(dict(r,source='replayed',starts=list(range(r['cut'],r['stop']))))
                summary=read(dst/'population.json')
                summary['expanded']=NEW+sum((1+(r['style']not in ['recovery','follow']))*len(r['starts'])for r in info)
                summary['starts']=BASE+sum(len(r['starts'])for r in info)
                write(dst/'population.json',summary)
            event_catalog(dst,info)
            valid=np.load(dst/'lengths.npy')
            draw=drawing(dst,info,32,mode,True)
            result={'original':report(draw,32,draw[0],np.r_[np.arange(0,len(draw[0])//32,1500),len(draw[0])//32],valid)}
            for p,r in choices:
                out,lims=reorder(draw,32,p,r)
                result[f'{p}-{r}']=report(draw,32,out,lims,valid)
                print(mode,p,r,result[f'{p}-{r}'],flush=True)
            write(A/f'{mode}_locality182.json',result)
if __name__=='__main__':compare()
