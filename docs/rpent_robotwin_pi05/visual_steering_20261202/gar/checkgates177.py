"""Report how often pure rules can avoid preview without losing a recorded action change."""
from observations177 import np, O, json
from geometry177 import gates,choose
from collections import Counter

def report(tag):
    with np.load(O/f'{tag}.npz') as a:
        q,l,o,z=(a[k]for k in ['q','left','obs','z'])
    witness=np.load(O/f'{tag}_patch.npy')
    r=gates(q,l,o,witness)
    recheck=z[:,9]=='1'
    acted=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    alert=z[:,4]!='continue'
    cost=z[:,8].astype(float)
    ns=lambda m:int(m.sum())
    def score(mask):
        m=mask&~recheck
        loss=m&acted
        return dict(skipped=ns(m),alerts_skipped=ns(m&alert),route_calls_skipped=ns(m&~np.isin(z[:,4],['review','continue'])),missed=ns(loss),
            missed_examples=z[loss,:8][:4].tolist(),sec=round(float(cost[m].sum()),3),share=round(float(cost[m].sum()/cost.sum()),5))
    free=r['free']
    wait=r['parked']&r['visible']
    lift=r['lift']&r['smooth']
    out=dict(seeds=len(set(z[:,0])),episodes=3648,rows=len(z),scenes_changed=len(set(z[acted,0])),changed=ns(acted),
        types=dict(Counter(z[acted,4])),reason=dict(Counter(z[acted,5])),cost_s=round(float(cost.sum()),3),
        forced_rechecks=ns(recheck),rail_unknown=ns(~np.isfinite(o[:,4])),results={})
    test={'approach':free,'wait_no_eye':r['parked'],'wait':wait,'lift_no_path':r['lift'],'lift':lift,
          'all':free|wait|lift,'with_fingers':free|wait|(lift&r['visible']),'first_two':free|wait}
    a,b=choose(q,l,o,witness)
    test.update(final_hold=a,final_lift=b,final=a|b,no_right_close=a&(q[:,:,13].min(1)>.60))
    for name,mask in test.items():out['results'][name]=score(mask)
    suspects=r['lift']&~r['smooth']
    out['lift_alerts']=dict(yes=ns(suspects),changed=ns(suspects&acted),old_changes=ns(r['lift']&acted),retained=ns(suspects&~acted))
    out['issues']=z[test['final']&~recheck&alert,:7][:12].tolist()
    out['example']=[]
    for i in np.flatnonzero((z[:,0]=='70')&(z[:,1]=='150')&(z[:,2]=='93000')&np.isin(z[:,3],['5','13','15'])):
        speed=np.linalg.norm(np.diff(l[i],axis=0),axis=1)*1000
        take=np.flatnonzero(speed>=25.)
        out['example'].append(dict(channel=int(z[i,3]),open_mm=round(float(o[i,1]-o[i,4])*1000,2),max_mm=round(float(speed.max()),2),
            at25=151+int(take[0]) if len(take)else None,tail_mm=round(float(l[i,-1,2]-l[i,-10,2])*1000,2),
            max_xy_span_mm=round(float(np.ptp(l[i,:,:2],axis=0).max())*1000,2),reason=z[i,5],cut=z[i,7],keep=bool(suspects[i])))
    return out,z[acted,:8].tolist()
def run():
    summary={};events={}
    for tag in ('panel','prior','early'):
        summary[tag],events[tag]=report(tag)
    (O/'gates177.json').write_text(json.dumps(summary,indent=2))
    (O/'events177.json').write_text(json.dumps(events))
    print('done')
if __name__=='__main__':run()
