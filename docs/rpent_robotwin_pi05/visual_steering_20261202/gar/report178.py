"""Perception errors and intervention counts. Offline outcomes never enter the rule."""
from offline178 import *
def summary(tag):
    q,l,xy,o,w,mass,z=read_batch(tag)
    sched=z[:,9]=='1'
    masked=check(q,l,xy,o,w,mass,sched)
    if tag in dict(SOURCES):assert not (masked&(w[:,0]<0)).any()
    old=np.logical_or(*choose(q,l,o,w))&~sched
    t=z[:,1].astype(int)
    op=o[:,1]-o[:,4]
    h=l[:,:,2]
    drop=(np.maximum.accumulate(h,axis=1)-h).max(1)
    speed=norms(np.diff(l,axis=1)).max(1)
    dist=norms(l[:,:,:2]-xy[:,None]).max(1)
    shut=q[:,:,6].max(1)<.2
    finger=(w[:,0]>90)&(w[:,0]<180)
    seen=finger&((w[:,1]>60)|(w[:,2]>500)|(mass>.6))
    outside=l[:,:,0].max(1)<-.12
    band=(op>-.02)&(op<.11)&(h[:,0]<.80)&shut&~sched
    still=(np.ptp(l,axis=1).max(1)<.02)&(abs(op)<.02)
    smooth=(speed<.025)&(drop<.01)
    matching=band&(dist<.03)
    assert np.array_equal(masked,matching&seen&(still|smooth))
    change=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    alert=z[:,4]!='continue'
    cpu=z[:,8].astype(float)
    def report(m):
        miss=m&change
        return dict(direct=int(m.sum()),missed=int(miss.sum()),alerts=int((m&alert).sum()),
                    decision_s=round(float(cpu[m].sum()),3),miss_reasons=dict(collections.Counter(z[miss,5])))
    levels=dict(baseline=old,position_only=matching,with_wrist=matching&seen,
            no_anchor=band&outside&seen&(still|smooth),no_wrist=matching&(still|smooth),
            no_mass=check(q,l,xy,o,w,mass*0,sched),hold=masked&still,lift=masked&~still,chosen=masked)
    out=dict(proposals=len(z),seeds=len(set(z[:,0])),interventions=int(change.sum()),
             total_decision_s=round(float(cpu.sum()),3),scheduled=int(sched.sum()),
             reasons=dict(collections.Counter(z[change,5])),tests={k:report(v)for k,v in levels.items()})
    if tag in dict(SOURCES):
        with np.load(V/f'{tag}_scene.npz')as a:truth=a['reference_xyz']
        init=np.maximum.accumulate(np.where(t==0,np.arange(len(t)),0))
        assert np.all(z[init,0]==z[:,0])
        travel=truth[init,4]-truth[:,4]
        valid=np.isfinite(op)
        initrows=(t==0)
        first=initrows&(z[:,3]==z[0,3])&(z[:,2]==z[0,2])
        assert first.sum()==len(set(z[:,0]))
        err=1000*norms(xy-truth[:,:2])
        opened=(op>=.125)
        actual=(travel>=.125)
        out['measure']=dict(reset_first192_xy_mm=pcts(err[first]),reset_all_xy_mm=pcts(err[initrows]),
            reset_first192_under20mm=int((first&(err<=20)).sum()),reset_all_missing=int((initrows&~np.isfinite(err)).sum()),
            tcp_xy_mm=pcts(norms(l[:,0,:2]-truth[:,6:8])*1000),tcp_xyz_mm=pcts(norms(l[:,0]-truth[:,6:9])*1000),
            tcp_direct_xy_mm=pcts(norms(l[masked,0,:2]-truth[masked,6:8])*1000),
            drawer_travel_abs_mm=pcts(abs(op-travel)*1000),drawer_unseen=int((~valid).sum()),
            open_tp=int((valid&opened&actual).sum()),open_tn=int((valid&~opened&~actual).sum()),
            open_fp=int((valid&opened&~actual).sum()),open_fn=int((valid&~opened&actual).sum()))
    if tag=='panel':
        show=((z[:,0]=='70')&(z[:,2]=='93000')&(t==150))|((z[:,0]=='924')&(t==117)&change)
        out['examples']=[]
        for i in np.flatnonzero(show):
            out['examples'].append(dict(seed=int(z[i,0]),step=int(t[i]),weights=z[i,2],channel=z[i,3],
                risk=z[i,5],stop=z[i,7],direct=bool(masked[i]),seen=bool(seen[i]),
                max_xy_mm=round(float(dist[i]*1000),1),stride_mm=round(float(speed[i]*1000),1),
                drop_mm=round(float(drop[i]*1000),1),drawer_mm=round(float(op[i]*1000),1)))
    return out
if __name__=='__main__':
    os.nice(15)
    results={tag:summary(tag) for tag,h in SOURCES+EXTRA}
    (V/'scores178.json').write_text(json.dumps(results,allow_nan=False))
    print('OK',list(results))
