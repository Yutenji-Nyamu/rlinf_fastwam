"""Paired drawer report from the fixed 48 native X scenes and the 182 historical panel."""
import json,sys
from pathlib import Path
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def audit(home):
    reference=read(home/'mid182/panel.json')['put_object_cabinet']
    root=home/'native186/scores/0'
    target=read(root/'native.json')
    assert target['n']==48 and target['task']=='put_object_cabinet'
    rows=[]
    for row in sorted(target['cases'],key=lambda r:r['seed']):
        seed=str(row['seed'])
        p=root/'5'/seed
        v=read(p/'result.json')
        assert v['seed']==row['seed'] and v['success']==row['success'] and v['settle']==200
        assert v['space']=='ee' and not v['reactive'] and v['checkpoint']==target['revision']
        assert all(z['audit']['steps']==10 and z['audit']['native'] for z in v['events'])
        with np.load(p/'tape.npz') as f:
            w,cmd=f['world'],f['commands']
        assert len(w)==v['steps']+1==len(cmd)+1
        item=w[:,0]; cabinet=w[:,1]
        rise=1000*(item[:,2]-item[0,2])
        x=dict(seed=int(seed),success=v['success'],stable=bool(v['success'] and v['stable']),
            steps=v['steps'],calls=len(v['calls']),
            max_lift_mm=round(float(rise.max()),1),end_lift_mm=round(float(rise[-1]),1),
            drawer_shift_mm=round(float((cabinet[0,1]-cabinet[:,1]).max()*1000),1),
            last120_left_open_commands=int(np.count_nonzero(cmd[-120:,7]>0)),
            execution_s=round(float(v['execution_s']),2),policy_s=round(float(v['policy_s']),2))
        for key in ('native','autonomous','reactive'):
            x['pi_'+key]=reference[key][seed]['success']
        rows.append(x)
    assert {str(x['seed']) for x in rows}==set(reference['native'])
    assert sum(x['success'] for x in rows)==target['success']
    paired={}
    for key in ('pi_native','pi_autonomous','pi_reactive'):
        paired[key]=dict(success=sum(r[key] for r in rows),
            only_x=[r['seed'] for r in rows if r['success'] and not r[key]],
            only_pi=[r['seed'] for r in rows if not r['success'] and r[key]])
    med={k:round(float(np.median([r[k] for r in rows])),2)
         for k in ('execution_s','policy_s','steps','calls')}
    return dict(version=target['revision'],n=len(rows),success=target['success'],stable=target['stable'],
                paired=paired,median=med,rows=rows)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]))))
