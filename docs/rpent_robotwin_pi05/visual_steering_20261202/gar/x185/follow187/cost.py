"""Cost of averaging paired expert routes under the action loss, restricted to the shared valid horizon."""
from exposure import *
import torch
from xmodel import loss_parts
from statistics import median
def main():
    torch.set_num_threads(2)
    w=Windows();records=read(folder/'exposure.json')['rows']
    bank={r['name']:r for r in read(D/'eval/step-050000/follow/report.json')['rows']}
    result=[]
    for ref in records:
        name=ref['name'];stage=ref['stage'];row=bank[name]
        j=ref['slot']-1;col=row['col']//7*10
        ka,kb=[b['k']for b in ref['branches']]
        n=int(min(w.length[ka],w.length[kb]))
        aa,bb=[w.action[w.starts[k]:w.starts[k]+n] for k in (ka,kb)]
        tgt=torch.tensor(np.stack([aa,bb]))
        pred=tgt.mean(0,keepdim=True).expand(2,-1,-1).clone()
        idx=[9,19]
        pred[:,:,idx]=torch.logit(pred[:,:,idx].clamp(1e-6,1-1e-6))
        base=tgt.clone()
        base[:,:,idx]=torch.logit(tgt[:,:,idx].clamp(1e-6,1-1e-6))
        mask=torch.zeros_like(tgt,dtype=torch.bool);mask[:,j,col:col+9]=True
        valid=torch.ones(2,n,dtype=torch.bool)
        cost=loss_parts(pred,tgt,mask,valid)-loss_parts(base,tgt,mask,valid)
        mm=row['hand']['mm']
        if mm['target_gap']<10:continue
        info=dict(name=name,stage=stage,n=n,slot=j+1,target=mm['target_gap'],gain=mm['target_gain'],
                 position=float(cost[0]),rotation=float(cost[1]),grip=float(cost[2]),total=float(cost.sum()),
                 must=all(v['mandatory']for v in ref['branches']),
                 exposure=sum(b['draws'] for b in ref['branches']))
        result.append(info)
    def summary(a):
        if not a:return dict(n=0)
        return dict(n=len(a),over_half=sum(r['gain']>=.5 for r in a),both_must=sum(r['must']for r in a),
          **{k:median(r[k]for r in a)for k in ['target','total','position','rotation','grip','exposure','gain','n'] if k!='n'})
    subsets={}
    for row in result:
        key=('order' if row['stage'].endswith('-order')else 'other')
        for k in [key,'all',row['stage'],str(row['gain']>=.5)]:subsets.setdefault(k,[]).append(row)
    stats={k:summary(a)for k,a in sorted(subsets.items())}
    for k in ['all','order','other','True','False']:print(k,stats[k])
    print([r for r in result if r['name']in('0-carry-near','104-handle-near','3-00-order-split','4-00-order-split')])
    (folder/'cost.json').write_text(json.dumps(dict(groups=stats,rows=result),allow_nan=False))
if __name__=='__main__':main()
