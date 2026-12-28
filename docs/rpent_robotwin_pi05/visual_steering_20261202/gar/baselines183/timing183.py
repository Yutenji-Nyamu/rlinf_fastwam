"""Summarize case and per-board telemetry without re-running a policy."""
import json
from pathlib import Path
import argparse
import numpy as np

def read(f):
    return json.loads(f.read_bytes())

def rows(f):
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()]

def summarize(root,cases,resource):
    track=[x for x in rows(resource) if isinstance(x,list) and len(x)>=4]
    data=[]
    for label in ('caseF1','caseP1','caseO1','caseO2'):
        t0,t1=[read(root/label/(name+'.json'))['time'] for name in ('started','returned')]
        series=[x for x in track if t0<=x[0]<=t1]
        for gpu in (5,6):
            for path in sorted((cases/label/f'card{gpu}').glob('*/result.json')):
                folder=path.parent
                info=read(path)
                if info.get('model') not in ('pear','fast','ora'):continue
                ev=rows(folder/'events.jsonl')
                times=[float(e['policy']['seconds'] if 'policy' in e else e['info']['sec']) for e in ev]
                # In O1, expert label collection preceded the policy rollout.
                last=path.stat().st_mtime
                minimum=max(t0,last-info['wall_s']-1) if label=='caseO1' else t0
                trace=[[round(a[0]-minimum,2),int(a[gpu-3][0])] for a in series if a[0]>=minimum and a[gpu-3]]
                assert trace and times
                with np.load(folder/'control.npz',allow_pickle=False) as x:
                    d=x['diagnostic']
                def displacement(k):
                    return round(float(np.linalg.norm(d[:,k:k+3]-d[:1,k:k+3],axis=1).max()*1000),3)
                result=dict(model=info['model'],trial=label,gpu=gpu,seed=info['seed'],mode=info['mode'],
                    successful=info['success'],stable=info['stable'],steps=info['n'],calls=len(times),
                    wall_s=info['wall_s'],model_seconds=round(sum(times),3),model_by_call_s=times,
                    board_peak_GiB=round(max(a[1] for a in trace)/1024,2),mem_trace=trace,
                    max_displacement_mm=dict(left_tcp=displacement(26),right_tcp=displacement(33),item=displacement(40)))
                if info['model']=='ora':
                    used=ev if info['mode']=='direct' else [e for e in ev if e['apply']<info['n']]
                    ik=np.array([r['ik_max_mm'] for r in used])
                    result.update(rig=info.get('rig','early'),applied_chunks=len(used),ik_over_5mm=int((ik>5).sum()),
                       ik_first_over_5mm=next((r['apply'] for r in used if r['ik_max_mm']>5),None),
                       ik_median_mm=round(float(np.median(ik)),3),
                       ik_peak_mm=round(float(ik.max()),3),limited_ticks=sum(r['saturated'] for r in used))
                else:result['decision_end_steps']=[r['step'] for r in ev]
                data.append(result)
    return dict(scope='One model and one simulation per board. Session samples include rendering, model loading and runtime. Trace columns are relative seconds and board MiB. Model times from policy only. IK is per applied chunk max before joint rate limits.',runs=data)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ['root','cases','resource','out']:parser.add_argument(k,type=Path)
    a=parser.parse_args()
    obj=summarize(a.root,a.cases,a.resource)
    a.out.write_text(json.dumps(obj))
    for r in obj['runs']:
        print(r['model'],r['trial'],r['mode'],r['calls'],r['wall_s'],r['model_seconds'],r['board_peak_GiB'],r['max_displacement_mm'],[r.get(k)for k in ['ik_first_over_5mm','ik_over_5mm','ik_median_mm','limited_ticks']])
