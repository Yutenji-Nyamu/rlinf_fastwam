"""Offline replay of the observed GAR174 run config. Compare only sampler eligibility and semantic anchor policy."""
import collections
from pick177 import dataset,out,ds,np,json
import guide174 as guide
def audit():
    d=dataset()
    c,n=d.catalog
    kind=np.full(len(n),'other',dtype='U32')
    focus=np.zeros(len(n),int)
    semantics=np.full((len(n),2),-1,int)
    traj=np.zeros(len(n),int)
    channel=ds.channel_index(d)
    nmap=np.arange(len(n));nmap[ds.BASE:ds.NEW]=np.arange(ds.RAW)
    traj[:ds.RAW]=1;traj[ds.RAW:ds.BASE]=2;traj[ds.BASE:ds.NEW]=1
    actual=[];mixed=[];res={'stages':[],'cases':{},'categories':{},'roles':{}}
    counts=collections.Counter()
    pos=ds.NEW
    for idx,r in enumerate(d.info):
        follow=r['style']=='follow'
        rep=1 if follow or r['style']=='recovery' else 2
        ln=len(r['starts'])
        if rep==2:nmap[pos+1:pos+2*ln:2]-=1
        traj[pos:pos+ln*rep]=idx+3
        if follow:
            group=r['stage']
            events=r.get('events') or {}
            roles={'grasp':['approach','pick'],'handle':['front'],'carry':['lift'],'place':['place'],'retreat':['clear']}
            expected=[events[k][1] if k!='clear' else r['cut']+24 for k in roles[group]]
            cr=res['roles'].setdefault(group,dict(routes=0,match=0,off=[]))
            cr['routes']+=1
            if r['goals']==expected:cr['match']+=1
            else:cr['off'].append([r['key'],r['goals'],expected])
            col=guide.COLUMNS.index(r['col'])
            for k,t in enumerate(r['starts']):
                p=pos+k
                old=np.argwhere(c[p]==2)
                a=0 if not len(old) else int(old[0,0])+1+t
                dest=next((v for v in r['goals'] if t<v<=min(t+100,r['stop'])),0)
                if dest:semantics[p]=[dest-t-1,r['col']]
                if t<=r['common'] and dest:focus[p]=1 if dest-t<=50 else 2
                kind[p]=('anchor' if a==dest else 'displaced') if dest else ('residual' if a else 'other')
                if a:
                    assert len(old)==1 and old[0,1]==col and t<a<=min(r['stop'],t+100)
                if r['key']=='8-handle-0' and t in (4,25,35,54,55,75,105):
                    res['cases'][str(t)]=dict(old=a,goal=dest,goal_mark=int(c[p,dest-1-t,col]) if dest else None)
        pos+=ln*rep
    assert pos==len(n)
    ns=lambda x:int(np.count_nonzero(x))
    unique=lambda x:len(np.unique(x))
    def draws(p):
        return {name:int(ns(kind[p]==name)) for name in ('anchor','displaced','residual','other')}
    for j in range(3):
        saved=np.load(out/f'part{j}.npz')
        a,m=saved['actual'],saved['mixed']
        actual.append(a);mixed.append(m)
        focus_ids=np.flatnonzero(focus)
        mask=focus[a]>0
        diff=abs(nmap[a]-nmap[m]);equal=a==m
        assert (traj[a]==traj[m]).all()
        res['stages'].append(dict(samples=len(a),different=ns(~equal),key_coverage=unique(a[mask]),key_mixed=unique(m[focus[m]>0]),
          key_exact_same=ns(mask&equal),key_draws=ns(mask),position_diff_p50_p99_max=np.percentile(diff,[50,99,100]).tolist(),
          starts=unique(nmap[a]),all_mixed_starts=unique(nmap[m]),valid=round(float(n[a].mean()),4),flat_valid=round(float(n[m].mean()),4)))
    a,m=map(np.concatenate,(actual,mixed))
    assert len(a)==3200000 and unique(nmap)==116079
    res['total']=dict(actual_coverage=unique(nmap[a]),mixed_coverage=unique(nmap[m]),different=ns(a!=m),same_channel=ns(channel[a]==channel[m]),changed_gt2=ns(abs(nmap[a]-nmap[m])>2),full=ns(n[a]==100),flat_full=ns(n[m]==100))
    for key,ids in [('normal',[0,1]),('fast',[2,3]),('careful',[4,5]),('high',[6,7]),('recovery',[8,9]),('follow',[10])]:
        subset=np.isin(channel[a],ids)
        res['categories'][key]=dict(samples=ns(subset),changed=ns(subset&(a!=m)),seen=unique(nmap[a[subset]]))
    res['keys']={}
    for tag,sel in [('all',channel==10),('near',focus==1),('far',focus==2)]:
        res['keys'][tag]=dict(windows=draws(np.flatnonzero(sel)),seen=draws(a[sel[a]]))
    assert ns(focus)==16503
    print(res['keys'],flush=True)
    changed=np.flatnonzero(kind=='displaced')
    # One isolated comparison. Promote the actual goal if in range. Keep the original random draws.
    new=c.copy()
    for p in changed:
        slot,col=semantics[p]
        assert new[p,slot,guide.COLUMNS.index(col)]==1
        new[p][new[p]==2]=0
        new[p,slot,guide.COLUMNS.index(col)]=2
    agg=collections.Counter()
    selected=a.reshape(-1,16,2).transpose(0,2,1)
    for step,rank in np.argwhere((kind[selected]=='displaced').any(-1)):
        ids=selected[step,rank]
        take=kind[ids]=='displaced'
        ticks,cols=semantics[ids[take]].T
        old=guide.targets((c,n),ids,1000,int(rank),int(step))
        alt=guide.targets((new,n),ids,1000,int(rank),int(step))
        ii=np.flatnonzero(take)
        assert alt[ii,ticks,cols].all()
        assert (old[~take]==alt[~take]).all()
        assert (old[:,:,[0,7,6,13]].sum((1,2))==alt[:,:,[0,7,6,13]].sum((1,2))).all()
        agg['original_received']+=ns(old[ii,ticks,cols])
        agg['received_if_promoted']+=len(ii)
        agg['missing_stage1']+=ns(~old[ii,ticks,cols]) if step<33500 else 0
    res['replay']=dict(agg)
    (out/'selection177.json').write_text(json.dumps(res,indent=2))
    print('done',agg)
if __name__=='__main__':audit()
