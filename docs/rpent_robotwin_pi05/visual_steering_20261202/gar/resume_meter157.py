"""Verify post-benchmark updates and a new complete save without touching the queue."""
import re,statistics as st,subprocess,time
from switch155 import M,G,read,write,sample
from run152 import JOBS
J=JOBS/'gar154-one'
def fresh():
    return [read(J/f'train143-{r}.json') for r in (0,1)]
def main():
    gate=G/'handoff157'
    k=read(gate/'saved.json')['step']
    launch=max(J.glob('launches/*'))
    assert launch.stat().st_mtime>read(gate/'resume.json')['ts']-1
    pat=r'(\d+)/80000 [^\r\n]+?time/step=([\d.]+), time/training=([\d.]+).*?train/loss=([\d.e+-]+)'
    def progress():
        return {int(i):(float(dt),float(c),float(l))for i,dt,c,l in re.findall(pat,(launch/'driver.log').read_text(errors='replace'))}
    for _ in range(500):
        if max(progress(),default=0)>=k+5:break
        time.sleep(2)
    else:raise TimeoutError('resume')
    vals=[]
    for _ in range(70):
        vals.append(sample())
        if read(J/'retention118.json')['latest']>k:break
        time.sleep(.95)
    r=dict(current_steps=[i['step']for i in fresh()],n=len(vals),seconds=round(vals[-1][0]-vals[0][0],2),
        util=[round(st.mean(x[j][1] for x in vals),1)for j in (2,3)],
        median_gib=[round(st.median(x[j][0]for x in vals)/1024,2)for j in (2,3)],
        peak_gib=[round(max(x[j][0] for x in vals)/1024,2)for j in (2,3)],
        min_free_host=round(min(x[1] for x in vals)/1024,2))
    print('updates',r,flush=True)
    for _ in range(500):
        if read(J/'retention118.json')['latest']>=k+500 and max(progress())>=k+501:break
        time.sleep(2)
    else:raise TimeoutError('new save')
    f=J/'checkpoints'/f'global_step_{k+500}'
    assert read(f/'size_complete.json')['step']==k+500 and read(f/'size_policy.json')['step']==k+500
    shards=[(f/'actor/local_shard_checkpoint'/f'checkpoint_rank_{i}.pt').stat().st_size for i in (0,1)]
    assert min(shards)>1000000
    t=progress()
    seen=[v for i,v in t.items() if k+2<=i<k+500]
    u=fresh()
    report=dict(window=r,from_step=k,first=min(t),last=max(t),updates=len(seen),time=round(st.median(s[0] for s in seen),4),
        new_step=k+500,new_bytes=shards,allocated=[v['allocated']for v in u],reserved=[v['reserved']for v in u],
        rank_steps=[v['step']for v in u],loss_mean=round(st.mean(x[2]for x in seen),8),
        duration_save=t.get(k+500,[0])[0],save_interval=round((f/'size_complete.json').stat().st_mtime-read(gate/'resume.json')['ts'],1))
    write(M/'resume157.json',report)
    print('verified',report,flush=True)
if __name__=='__main__':main()
