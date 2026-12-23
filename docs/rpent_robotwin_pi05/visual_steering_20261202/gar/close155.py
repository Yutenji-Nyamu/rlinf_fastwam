"""Audit the complete 19 conditions and separate release/benchmark time from evaluation time."""
from pathlib import Path
from collections import Counter
from statistics import median,mean
import sys,time,json
from switch155 import S,G,M,W,read,write,NOW
def readlines(path):
    for x in path.read_bytes().splitlines():
        try:yield json.loads(x)
        except ValueError:continue
def audit(step):
    r=S/f'runtime-global_step_{step}'
    plan=read(r/'plan.json')
    data=read(r/'measured152.json')
    v=read(r/'verified.json')
    m=dict()
    for e in plan['entries']:
        root=Path(e['out'])
        k=e['budget']
        rows=data['episodes'][str(k)]
        score=next(x for x in data['scores']if x['channel']==k)
        assert len(rows)==len(list(root.glob('seed-*/group141.json')))==score['count']==192
        issued=Counter(q['seed']for f in root.glob('batches-g*.jsonl') for b in readlines(f)for q in b['requests'])
        expected={}
        for sid,rec in rows.items():
            d=root/f'seed-{sid}'
            assert (d/'review142.mp4').stat().st_size>0 and (d/'executed142.npz').stat().st_size>0
            expected[int(sid)]=sum(1+y['extra_calls']for y in readlines(d/'reaction.jsonl'))
            assert expected[int(sid)]>0
        assert issued==expected
        success=[x['steps']for x in rows.values()if x['ok']]
        assert len(success)==read(root/'verified.json')['success']==score['success']
        delta={name:metric['median']for name,metric in score['delta'].items()}
        m[k]=dict(count=len(rows),success=len(success),median_steps=median(success),delta=delta,pairs=score['pairs'],
                  style=score['style'],cfg=score['cfg'],requests=sum(issued.values()),batches=score['width']['batches'])
    clocks=dict(loaded=v['load_s'],runtime=v['rollout_s'],total=v['total_s'])
    if step==45000:
        stamped=next(x for x in readlines(M/'formal-resource154.jsonl') if x[0]==45000)[1]
        start=(S/'runtime-global_step_50000/verified.json').stat().st_mtime
        gate=read(W/'armed.json')['at']
        resumed=(W/'choice.json').stat().st_mtime
        end=(r/'verified.json').stat().st_mtime
        full=end-start;gap=resumed-gate
        near=[x for x in readlines(W/'actual.jsonl')if resumed-5<=x[0]<=end]
        overlap=time.mktime(time.strptime(time.strftime('%Y-%m-%d',time.localtime(resumed))+' 16:18:24','%Y-%m-%d %H:%M:%S'))
        solo=[x for x in near if x[0]<overlap]
        post=[x for x in near if x[0]>=overlap]
        clocks.update(earliest_sample_offset=round(stamped-start,2),before_switch=round(gate-start,2),
            handoff_and_trials=round(gap,2),wall=round(full,2),total=round(full-gap,2),
            resume_telemetry=[dict(name=name,mem_mib=[max(x[i][0]for x in frames)for i in (2,3)],
                 gpu_util=[round(mean(x[i][1]for x in frames),1)for i in (2,3)],
                 free_host_mib=min(x[1]for x in frames))for name,frames in [('before_capture',solo),('with_capture',post)]if frames])
    clocks['per_192']=round(clocks['total']/len(m),2)
    return dict(timing=clocks,scores=m)
def main():
    if sys.argv[1]=='check':
        print('check',[(step,audit(step)['timing'])for step in (44000,50000)],flush=True)
        return
    while not (S/'overall.json').exists():
        if not (W/'control.log').is_file():return
        time.sleep(12)
    summary=read(S/'overall.json')
    assert summary['episodes']==3648 and summary['groups']==19
    result={step:audit(step)for step in [44000,50000,45000]}
    assert sum(len(x['scores'])for x in result.values())==19
    write(M/'complete155.json',result)
    print('complete',[(n,f['timing']['per_192'])for n,f in result.items()])
if __name__=='__main__':main()
