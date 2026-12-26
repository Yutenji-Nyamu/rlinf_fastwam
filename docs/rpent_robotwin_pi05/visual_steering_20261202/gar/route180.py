"""Conservative empirical test of release screening in the offline controller."""
from causal180 import load,review,M,np,json
from equiv179 import rows,proposals,module,branch,bypass
def run():
    q,l,xy,o,w,mass,z=load('h100')
    prev=np.full(len(z),np.nan);last={}
    for i,(seed,t,ck,style,*_) in enumerate(z):
        k=seed,ck,style
        if int(t) and k in last and q[last[k],0,6]<.2:prev[i]=w[last[k],0]
        last[k]=i
    valid,masks=review(q,l,xy,o,w,mass,prev)
    # After a significant vertical excursion or with a missing reference, request another check.
    grip=q[:,:,6]
    release=(grip>.2).argmax(1)
    h=l[:,:,2]
    descent=np.maximum.accumulate(h,axis=1)-h
    travel=descent[np.arange(len(z)),release]
    prior=bypass(q,l,xy,o,w,mass,z[:,9]=='1')
    # No episode ID, model, style, or outcome enters the screening rule.
    eligible=valid&~masks['history']&(z[:,9]!='1')&np.isfinite(l).all((1,2))
    test=prior|(eligible&(travel<=.05))
    ctrl=module(M.parent/'eval174ext/verify148.py','controller').Controller
    y=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    out=dict(screens={},by_model={})
    for k,skip in [('before',prior),('wrist',prior|eligible),('with_travel',test)]:
        out['screens'][k]=dict(total=len(z),skip=int(skip.sum()),missed=int((skip&y).sum()),
            historical_seconds=float(z[skip,8].astype(float).sum()),seconds=float(z[:,8].astype(float).sum()))
    print(out,flush=True)
    for step in np.unique(z[:,2]):
        sub=z[:,2]==step
        out['by_model'][step]=[int(sub.sum()),int((test&sub).sum()),int((test&sub&y).sum())]
    index=0;eq=0;diff=[]
    for step,ch,f in rows():
        for r in proposals(f):
            i=index;index+=1
            assert [str(r['seed']),str(r['start']),step,ch]==z[i,:4].tolist()
            if not test[i]:continue
            if branch(r,q[i,1:],ctrl,True)==branch(r,q[i,1:],ctrl,False):eq+=1
            else:diff.append(i)
    assert index==len(z)
    out.update(same=eq,different=diff)
    print(out)
    (M/'round180/route180.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':run()
