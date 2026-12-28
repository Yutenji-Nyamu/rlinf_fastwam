"""Compare desired and reached TCP on matched, complete five-step blocks.
Post-hoc only. A second run from the same reset provides an expert path for scale.
"""
from pathlib import Path
import sys,json
import numpy as np
from arm183 import load,poses

def read_v(path):
    with np.load(path/'control.npz') as x:
        data=x['diagnostic']
        q=x['actions']
    tcp=np.stack((data[:,26:29],data[:,33:36]),axis=1)
    assert len(data)==len(q)+1
    return data,tcp,q

def norms(p):
    return np.linalg.norm(p,axis=-1)*1000

def compare(cases,run):
    ref=cases/'caseO1/card5/dynamic_1.0-0'
    refdata,reftcp,_=read_v(ref)
    data,tcp,q=read_v(run)
    assert len(q)==400 and np.allclose(reftcp[0],tcp[0])
    assert np.array_equal(data[0,40:46],refdata[0,40:46])
    events=[json.loads(line) for line in (run/'events.jsonl').read_text().splitlines()]
    arms=load(run/'kinematics.npz')
    fk=np.array([poses(arms,u)[:,:3]for u in q])
    goals=[];index=[]
    for i,row in enumerate(events):
        if row['apply']+5>len(q):continue
        with np.load(run/('pred%03d.npz'%i))as f:
            goals.extend(f['raw'][:,:,:3])
        index.extend(range(row['apply'],row['apply']+5))
    goals=np.array(goals);index=np.array(index)
    pos=tcp[index+1]
    assert pos.shape==goals.shape
    rows=[]
    for stop in (5,25,50,60,70,100,200,400):
        ids=index<stop
        if not ids.any():continue
        goal=goals[ids][-1]
        r=dict(step=stop,
            model_delta_at_end_mm=np.round((goal-tcp[0])*1000,1).tolist(),
            actual_delta_at_end_mm=np.round((tcp[stop]-tcp[0])*1000,1).tolist(),
            goal_to_command_mm=np.round(np.percentile(norms(goals[ids]-fk[index[ids]]),[50,95,100]),3).tolist(),
            goal_to_actual_mm=np.round(np.percentile(norms(goals[ids]-pos[ids]),[50,95,100]),3).tolist(),
            command_to_actual_mm=np.round(np.percentile(norms(fk[index[ids]]-pos[ids]),[50,95,100]),3).tolist())
        if stop<len(reftcp):
            r['reference_delta_at_end_mm']=np.round((reftcp[stop]-tcp[0])*1000,1).tolist()
            r['model_to_reference_at_end_mm']=np.round(norms(goal-reftcp[stop]),2).tolist()
        rows.append(r)
    return dict(model='ora',name=run.name,trial=run.parents[1].name,steps=len(index),trace=rows)
if __name__=='__main__':
    cases=Path(sys.argv[1]);runs=[]
    for label in ('caseO1','caseO2'):
        for x in ['card6/direct-0','card5/offset-0']:
            r=compare(cases,cases/label/x);runs.append(r)
            if label=='caseO2' and 'direct' in x:
                for v in r['trace']:
                    if v['step'] in (5,50,70,400):print(v)
    Path(sys.argv[2]).write_text(json.dumps(dict(units='mm',test='direct or 5 step offset. Cumulative p50, p95 and max per hand/tick. FK after limiting. Reference is the separately executed 0 demo, not a required route.',runs=runs)))
