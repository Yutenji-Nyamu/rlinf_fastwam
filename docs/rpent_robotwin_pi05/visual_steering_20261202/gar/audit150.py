"""Retain portable counts, switch traces and post-cache timings, without host details."""
from speed150 import read,G,H,jobs,stat,progress
from pathlib import Path
import json,time,hashlib,re,ast
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
    ticket=read(H/'panel150.json')
    assert ticket['stage']=='queued' and sha(G/'eval149/eval142.py')==ticket['appended']
    live=read(G.parent.parent/'queue.json')
    assert live['pid']==ticket['pid'] and live['cards']==[5,6]
    checked={}
    for arm in 'ab':
        directory=G/f'train149{arm}'
        items=read(H/'ready149.json')[arm]['files']
        assert all(sha(directory/k)==v for k,v in items.items())
        checked[arm]=len(items)
    planned={}
    for name in ['eval142_planner.py','pose141.py','route140.py','eval142clock.npz','eval142_policy.py','verify148.py','record142.py']:
        assert sha(G/'eval148'/name)==sha(G/'eval149'/name)
        planned[name]=sha(G/'eval149'/name)
    front=next((G/'one-selection149front').glob('rollouts/*/formal/A'))
    auto=next((G/'one-selection143').glob('rollouts/*guided-k0-48000-*/formal/A'))
    details=[]
    for s in [572,1323,1519,1681,1692,871,1242,1490,1891,1895]:
        base=front/f'seed-{s}'
        events=[]
        for x in map(json.loads,(base/'reaction.jsonl').read_bytes().splitlines()):
            if x['outcome']=='autonomous':continue
            attempts=[]
            for a in x['attempts']:
                attempts.append(dict(reason=a['why'],**{k:y for k,y in a['metrics'].items()
                      if k in ('open12','retreat_mm','first_open','distance_mm','hit_slip','near','frames')}))
            events.append(dict(step=x['start'],route=x['decision']['route'],outcome=x['outcome'],goals=len(x['executed_goals']),attempts=attempts))
        details.append(dict(seed=s,events=events))
    old={}
    for k in range(5):
        res=read(next((G/'one-selection143').glob(f'rollouts/*guided-k{k}-48000-*/formal/A/verified.json')))
        old[k]={key:res[key]for key in ['actual_counts','calls','success','failed']}
        assert sum(old[k]['actual_counts'])==old[k]['calls']
    job=jobs/'gar149a-one'
    steps={}
    ck=[]
    for f in sorted(job.glob('launches/*/driver.log')):
        raw=f.read_bytes()
        for m in progress.finditer(raw):steps[int(m[1])]=float(m[5])
        for entry in re.findall(rb"gar_checkpoint_timing\s*(\{'step': [^}\r\n]+\})",raw):
            ck.append(ast.literal_eval(entry.decode()))
    rr=[]
    for i in [0,1]:
        r=read(job/f'train143-{i}.json')
        c=r['cache']
        rr.append(dict(rank=i,step=r['step'],active=r['allocated'],reserved=r['reserved'],
                       entries=c['entries'],warm=c['warm_batches'],conflicts=c['conflicts'],error=c['error']))
    clock={}
    for a,b in [(1,12),(13,61),(62,76),(77,130),(131,499),(501,999),(1001,1499),(1501,1999),(2001,4999)]:
        if max(steps)<a:break
        clock[f'{a}-{min(b,max(steps))}']=stat([t for i,t in steps.items() if a<=i<=b and i%500])
    saves=[(i,t)for i,t in steps.items()if i%500==0]
    timings=dict(update=live['stage'],at=time.strftime('%Y-%m-%d %H:%M:%S %z'),step=max(steps),ranks=rr,normal=clock,saves=saves,
                 recent=stat([t for i,t in steps.items() if i>max(steps)-200 and i%500]),
                 after=stat([t for i,t in steps.items() if i>130 and i%500]))
    ticket.pop('pid')
    assert all(x['entries']==20080 and not x['conflicts'] and not x['error'] for x in rr)
    good=[]
    for f in sorted((job/'checkpoints').glob('global_step_*/size_complete.json')):
        row=read(f)
        good.append({k:row[k] for k in ['step','storage','bytes','save_seconds']})
    out=dict(ticket=ticket,trainer_files=checked,evaluation=planned,original48=old,front48=details,
             timings=timings,save_detail=ck,retained_full=good)
    (H/'audit150.json').write_text(json.dumps(out,indent=1)+'\n')
    print(timings['at'],max(steps),rr,timings['after'],saves[-4:])
if __name__=='__main__':main()
