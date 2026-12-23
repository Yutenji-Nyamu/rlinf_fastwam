"""Summarize both ranks, retain the first-step OOM figures, verify the resumed save. No raw machine paths."""
from pathlib import Path
import json,math,re,time,statistics,sys
from switch155 import G,M,read,write
from handoff158 import J,sha
from serve159 import choose
from gate157 import validate
H=G/'handoff160'
def export():
    proof=read(H/'decision.json')
    good=read(G/'probe160-32-12/passed143.json')
    assert proof['choice']==[[32,12]] and choose(proof['trials'])==[(32,12)]
    assert read(H/'same-ready.json')['inputs']==proof['inputs']
    trials=proof['trials']
    demo=trials[0]
    assert demo['updated'] and demo['conflict']==[0,0]
    rows=good['rows']
    for r in rows:
        assert r['step']==12 and r['trainable']==693436448
        assert len(r['loss'])==12 and all(math.isfinite(t) for t in r['loss'])
        assert r['cache']['shared130'] and r['cache']['warm_batches']==8
    assert len(demo['changes'])==2 and all(a['expert']>0 for a in demo['changes'])
    steps=list(map(max,zip(*(r['step_seconds']for r in rows))))
    assert abs(statistics.median(steps[5:11])-demo['warm_s'])<1e-7
    proof.update(trainable=rows[0]['trainable'],step_seconds_slower_rank=steps,loss=[r['loss']for r in rows])
    for b in trials:
        path=G/('probe160-%s-%s'%(b['batch'],b['layers']))
        assert read(path/'images.json')['inputs']==proof['inputs']
        if b['batch']==32:continue
        assert not b['ok']
        log=max(path.glob('trials/*/probe152/launches/*/driver.log'))
        msg=log.read_text(errors='replace')
        data=re.findall(r'CUDA out of memory\. Tried to allocate ([\d.]+) MiB.*?of which ([\d.]+) MiB is free',msg)
        assert data and '0/12' in msg
        b.update(error='CUDA out of memory',failed_at_update=1,request_mib=float(data[0][0]),free_mib=float(data[0][1]))
    record=read(M/'queue159.json')
    assert record['sweep']==sha(M/'sweep160.py') and record['timing']==sha(H/'decision.json')
    assert record['hook']==sha(M/'handoff158.py')
    proof['queue']={k:record[k]for k in ('steps','groups','episodes','lanes','retention','starts','selected','stages')}
    step=read(J/'retention118.json')['latest']
    assert step>=79000
    validate(step)
    after=[read(J/f'train143-{i}.json')for i in [0,1]]
    assert min(r['step']for r in after)>=79000 and not any(r['cache']['conflicts']for r in after)
    proof['return']={'from':proof['step'],'complete':step,'rank_steps':[r['step']for r in after],
        'hits':[r['cache']['warm_batches']for r in after],'batches':[r['cache']['batches']for r in after],
        'loss':read(J/'checkpoint-loss-history.json')[str(step)]}
    proof['saved']=read(H/'saved.json')['ts']
    proof['measurement_time']=proof.pop('time')
    proof['receipt_time']=time.time()
    write(M/'perf160.json',proof)
    print('valid',proof['choice'],proof['return'],flush=True)
if __name__=='__main__':export()
