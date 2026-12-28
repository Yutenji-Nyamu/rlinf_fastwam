"""Read-only: handle route offset vs midpoint and the free action. Input dense158, follow report path."""
from pathlib import Path
import numpy as np
import json,sys
def inspect(base,report):
    rec=json.loads(report.read_bytes())['rows']
    pool={(r['group'],float(r['branch'])):r for r in json.loads((base/'manifest.json').read_bytes()) if r['style']=='follow'}
    tabs={}
    with np.load(report.with_suffix('.npz')) as signals:
        for item in rec:
            name=item['name']
            if item['stage'] not in ('0-near-handle','0-far-handle'):continue
            t=item['clock']+item['slot']
            u=item['col']
            assert u==7
            ref=np.stack([np.load(base/'state'/(pool[name.rsplit('-',1)[0],k]['key']+'.npy'))[t,u:u+6] for k in (0,1)])
            pred=np.stack([signals[name+'-'+str(k)][item['slot']-1,u:u+6] for k in (0,1,'free')])
            d=ref[1]-ref[0]
            idx=np.abs(d).argmax()
            assert np.count_nonzero(abs(d)>1e-5)==1
            assert abs((pred[1,idx]-pred[0,idx])/d[idx]-item['gain'])<1e-4
            vals=np.rad2deg(np.r_[ref[:,idx],pred[:,idx]])
            a,b,x,y,z=map(float,vals)
            s=abs(b-a)
            middle=(a+b)*.5
            tabs[name]=dict(axis=int(idx)+1,values=[round(float(v),4)for v in vals],
                gap=s,delta=abs(x-y),center=abs((x+y)*.5-middle),
                free=abs(z-middle),shift=abs((x+y)*.5-z),
                closer=all(abs(middle-v)<min(abs(a-v),abs(b-v)) for v in (x,y)))
    assert len(tabs)==36
    return {'fields':['goalA','goalB','predA','predB','free'],'unit':'degrees','items':tabs}
if __name__=='__main__':
    print(json.dumps(inspect(*map(Path,sys.argv[1:]))))
