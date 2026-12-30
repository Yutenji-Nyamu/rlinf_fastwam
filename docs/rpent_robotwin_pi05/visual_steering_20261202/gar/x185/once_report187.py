"""Aggregate per-scene paired physical results from once187.py, never select by success."""
from pathlib import Path
import statistics as st
import json,sys
def aggregate(cases):
    def stats(key):
        flips=[x['seed'] for x in cases if x[key]['ok']!=x['ok']]
        return dict(ok=sum(x[key]['ok'] for x in cases),
                    stable=sum(x[key]['ok']and x[key]['stable']for x in cases),
                    gains=sum(x[key]['ok']and not x['ok']for x in cases),
                    losses=sum(x['ok']and not x[key]['ok']for x in cases),changed=len(flips),
                    physical_seconds=round(sum(x[key]['phys_s']for x in cases),3),
                    ms_per_action=round(1000*sum(x[key]['phys_s']for x in cases)/sum(x[key]['n']for x in cases),3),
                    median_object_drift_40mm=round(st.median(x[key]['drift40_mm']for x in cases),5))
    return dict(n=len(cases),original=sum(x['ok']for x in cases),
                original_seconds=round(sum(x['exec_s']for x in cases),3),
                original_steps=sum(x['steps']for x in cases),
                ms_per160=round(160000*sum(x['ik_s']for x in cases)/sum(x['steps']for x in cases),3),
                median_joint_deg=round(st.median(x['median_joint_deg']for x in cases),5),
                once=stats('once'),logged=stats('logged'),
                both_wrong=sum(x['once']['ok']!=x['ok'] and x['logged']['ok']!=x['ok'] for x in cases))
def report(dir):
    rows=sorted((json.loads(p.read_bytes()) for p in dir.glob('*.json')),key=lambda x:(x['t'],x['seed']))
    assert len(set((x['t'],x['seed'])for x in rows))==len(rows)
    return dict(tasks=[aggregate([x for x in rows if x['t']==i]) for i in range(5)],total=aggregate(rows),cases=rows)
if __name__=='__main__':
    r=report(Path(sys.argv[1]))
    assert r['total']['n']==240 and r['total']['original']==177
    print(json.dumps(r))
