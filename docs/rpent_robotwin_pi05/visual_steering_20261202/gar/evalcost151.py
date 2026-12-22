"""Attribute wall intervals per lane for the 187 archive. A queued recheck reuses decision.cpu_s."""
from zipfile import ZipFile
from collections import Counter
import numpy as np
import json,sys
def audit(z):
    rows={}; lanes={};samples=[]; bytime={};extra=0; repeats=[]; queries=0
    for key in sorted(z.namelist()):
        if not key.endswith('group141.json'):continue
        group=json.loads(z.read(key))
        lane=group['lane']
        bucket=lanes.setdefault(lane,dict(build=0.,run=0.,cpu_first=0.,proposals=0))
        bucket['build']+=group['build'];bucket['run']+=group['run']
        examples=list(map(json.loads,z.read(key.replace('group141.json','reaction.jsonl')).splitlines()))
        first={}; expensive=0.
        for item in examples:
            d=item['decision']; k=d['first'];seconds=d['cpu_s']
            bucket['proposals']+=1; extra+=item['extra_calls']
            if k!=item['start']:
                assert k in first and first[k]==seconds
                repeats.append(seconds)
                continue
            assert k not in first
            first[k]=seconds;queries+=1
            bucket['cpu_first']+=seconds; samples.append(seconds)
            if item['outcome']=='autonomous':
                bytime.setdefault(k,[]).append(seconds)
            else:expensive+=seconds
        rows[examples[0]['seed']]=[lane,group['run'],sum(first.values()),expensive]
    assert len(rows)==192 and len(lanes)==8
    service={}
    for i in [5,6]:
        logs=list(map(json.loads,z.read(f'formal/A/batches-g{i}.jsonl').splitlines()))
        assert all(b['batch_size']==len(b['requests']) and all(q['numerical_width']==16 for q in b['requests']) for b in logs)
        service[i]=dict(batches=len(logs),hist=dict(Counter(b['batch_size'] for b in logs)),
            real=sum(b['batch_size'] for b in logs),included_work_sec=sum(b['seconds'] for b in logs),
            mid_ms=np.median([b['seconds'] for b in logs])*1000,
            span_sec=logs[-1]['time']-logs[0]['time'])
    assert sum(v['real']for v in service.values())==queries+len(repeats)+extra
    return dict(lanes=lanes,query_count=queries,proposals=queries+len(repeats),extra=extra,
        repeated=len(repeats),duplicated_sec=sum(repeats),service=service,
        cpu_wall_sec=sum(samples),cpu_median=float(np.median(samples)),
        cpu_auto={t:[len(s),np.median(s)]for t,s in bytime.items()if len(s)>=30},
        long_queries=sum(t>10 for t in samples),long_cpu=sum(t for t in samples if t>10),
        slowest=sorted([[k,*v] for k,v in rows.items()],key=lambda x:-x[2])[:10])
if __name__=='__main__':
    with ZipFile(sys.argv[1]) as z:print(json.dumps(audit(z),indent=1))
