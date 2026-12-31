"""Summarize object motion after the episode. No access to world or results during inference."""
from pathlib import Path
import numpy as np,json,sys
V=Path(__file__).resolve().parents[2]/'handoff182/astra187/v2/serial187'
def get(tag):
    dest=V/('learn188-'+tag)
    read=lambda p:json.loads(p.read_bytes())
    rows=[]
    assert (dest/'done.json').exists()
    old=V/'ten-mid-gar187-five-50000'
    for key in read(dest/'keys.json'):
        path=dest/key
        t,s=map(int,key.split('-')[:2])
        r=read(path/'result.json')
        with np.load(path/'executed.npz')as buf:
            world=buf['world']
            cmd=buf['commands']
        assert r['steps']==len(cmd)==len(world)-1
        records=r['history']
        trace=[]
        for h in records:
            j=h['start']
            v=h['asked']
            left=h['budget']['remaining_total']
            lo=max(1,[700,800,700,800,500][t]-j-160*left)
            assert lo<=160
            trace.append(dict(step=j,min_steps=lo,direct=v['decision']=='direct',
                        direct_executed=h.get('direct',0),direct_impossible=lo>60,
                        changed_feedback='误差' in read(path/f"frame-{len(trace):03d}.json")['plan'] if h['version']>1 else False))
        dh=(world[:,:,2]-world[:1,:,2])*1000
        drops=np.where(dh.min(1)<-300)[0]
        idx=int(drops[0]) if drops.size else None
        switches=[(int(i)+2,'LR'[u],round(float(cmd[i+1,6+7*u]),3)) for i,u in zip(*np.where((cmd[1:,[6,13]]>.5)!=(cmd[:-1,[6,13]]>.5)))]
        data=dict(key=key,t=t,s=s,success=bool(r['success']),below_table=idx,
               calls_after_drop=sum(h['start']>=idx for h in records) if idx else 0,
               direct_too_short=sum(v['direct'] and v['direct_impossible'] for v in trace),
               direct_minimum=sum(v['direct'] and 1<v['min_steps']<=60 for v in trace),
               repeated_frames=sum(h['version']>1 for h in records),
               feedback_count=sum(x['changed_feedback']for x in trace),
               initial_diff=float(np.max(abs(np.load(old/key/'frame-000.npy')-np.load(path/'frame-000.npy')))),
               max_lift=np.round(dh.max(0).astype('float64'),1).tolist())
        if t==1 and s==74:
            data.update(switches=switches[:8],lift={k:round(float(dh[k,0]),1)for k in (80,193,213,220,225,230,235,240) if k<len(dh)})
        rows.append(data)
    return rows
if __name__=='__main__':print(json.dumps(get(sys.argv[1])))