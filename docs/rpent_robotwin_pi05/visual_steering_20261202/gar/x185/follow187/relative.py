"""Check the loss-scale hypothesis against joint-space GAR using the same two true branches."""
from exposure import *
import torch
from statistics import median
from guide182 import weighted

def main():
    torch.set_num_threads(1)
    yml=L.parents[4]/'training/config/sidney_sft_base.yaml'
    cfg=next(a.strip().split(': ',1)[1]for a in yml.read_text().splitlines()if 'norm_stats_path:'in a)
    std=np.array(read(Path(cfg))['norm_stats']['actions']['std'])[:14]
    stats={r['name']:r for r in read(folder/'cost.json')['rows']}
    done=[]
    for ref,j,arm,rgb,state,paths in cases('joint'):
        if ref['name']not in stats:continue
        item=stats[ref['name']]
        n=item['n']
        q=np.stack([paths[k][:n] for k in (0,1)]).astype('d')
        # The normalization mean cancels in pair differences.
        err=torch.as_tensor(((q-q.mean(0,keepdims=True))/(std+1e-6))**2)
        mask=torch.zeros_like(err,dtype=torch.bool);mask[:,j,arm]=True
        pi=float(weighted(err,torch.ones(2,n,dtype=torch.bool),mask))
        group='drawer_order' if ref['stage'].startswith('0-order')else ('paired_order' if ref['stage'].endswith('-order')else 'local')
        done.append(dict(name=ref['name'],group=group,pi=pi,x=item['total'],gain=item['gain']))
    reports={}
    for group in ['local','paired_order','drawer_order']:
        sub=[r for r in done if r['group']==group]
        reports[group]=dict(n=len(sub),**{key:median(r[key]for r in sub)for key in ['pi','x','gain']})
    print('costs',reports)
    print('ratio',{k:reports['paired_order'][k]/reports['local'][k]for k in ['pi','x']})
    (folder/'relative.json').write_text(json.dumps(dict(groups=reports),allow_nan=False))
if __name__=='__main__':main()
