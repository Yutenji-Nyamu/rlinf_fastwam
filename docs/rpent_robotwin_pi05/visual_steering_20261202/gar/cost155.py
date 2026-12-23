"""Read-only decision cost and rule screening. No success field used for proposed gates."""
from pathlib import Path
import os,sys,time,json,collections
import numpy as np
M=Path(__file__).resolve().parent
S=M.parent/'style-selection152'
read=lambda p:json.loads(p.read_bytes())
def inspect(step):
    root=S/f'runtime-global_step_{step}'
    report={}
    trace=[]
    for e in read(root/'plan.json')['entries']:
        out=Path(e['out'])
        for f in sorted(out.glob('seed-*/group141.json')):
            path=f.parent
            result=read(path/'result.json')
            reactions=[json.loads(s)for s in (path/'reaction.jsonl').read_bytes().splitlines()]
            prior=0
            xyz0=read(path/'initial.json')['xyz'][0]
            states=None
            for i,x in enumerate(reactions):
                d=x['decision'];t=x['start'];who=d['route'];why=d.get('reason','')
                attempt=x['attempts']
                te=float(d.get('cpu_s',0)) if d.get('first',t)==t else 0
                if t>=1 and states is None:
                    with np.load(path/'scorer.npz')as z:states=z['step_xyz_tcp_grip_qpos']
                o=states[t-1,1:4] if t else xyz0
                l=np.linalg.norm(o[:2]-np.array(xyz0)[:2])
                lost=(o[2]<xyz0[2]-.23 or l>.85)
                block=d.get('blocked_route',who)
                arm=block in ('prevent','regrasp')
                checks=[r for r in attempt if r['mode']=='guided']
                jaw=sum(r['metrics']['open12']<.8 for r in checks) if arm else 0
                row=[e['budget'],result['seed'],bool(result['native_success']),t,x['outcome'],who,why,te,
                   int(lost),int(len(checks)),int(jaw),int(arm and t>608),d.get('veto',''),int(prior),block]
                trace.append(row)
                prior=who=='review'
    (M/f'time155v-{step}.json').write_text(json.dumps(trace))
    def group(mask):
        rows=[r for r in trace if mask(r)]
        return [len(rows),round(sum(r[7]for r in rows),1),sum(r[9]for r in rows),sum(r[10]for r in rows)]
    for field in (4,5,6):
        report[str(field)]={v:group(lambda r:r[field]==v)for v in sorted(set(r[field]for r in trace))}
    report.update(all=group(lambda r:True),repeat=group(lambda r:r[5]=='review' and r[13]),
      expired=group(lambda r:r[11]),flight=group(lambda r:r[8]),flight_actions=group(lambda r:r[8] and r[4]!='autonomous'),
      repeated_flight=group(lambda r:r[8] and r[13]),lost_succeeded=group(lambda r:r[8] and r[2]),
      after300=group(lambda r:r[3]>=300),failure=group(lambda r:not r[2]),initial=group(lambda r:r[3]==0))
    return report
if __name__=='__main__':
    for s in (44000,50000,45000):
        if (S/f'runtime-global_step_{s}/verified.json').exists():
            a=inspect(s);print(s,a['all'],a['flight'],flush=True)
            (M/f'cost155v-{s}.json').write_text(json.dumps(a,indent=1))
