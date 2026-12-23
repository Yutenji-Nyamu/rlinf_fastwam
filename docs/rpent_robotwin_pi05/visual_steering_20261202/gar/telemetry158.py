"""Read-only resource sample while 80k is running. No CUDA context."""
import time,statistics,shutil
from switch155 import sample,G,M,read,write
def run():
    job=G.parents[1]/'queue.json'
    q=read(job)
    assert q['stage']=='gar152_extend154'and q['target']==80000
    from pathlib import Path
    J=Path(q['directory'])
    seq=[]
    for i in range(30):
        seq.append(sample())
        time.sleep(2)
    assert read(job)['pid']==q['pid']
    ranks=[read(J/f'train143-{i}.json') for i in (0,1)]
    result=dict(last=time.strftime('%Y-%m-%d %H:%M:%S'),samples=len(seq),span=seq[-1][0]-seq[0][0],
        gpus=[dict(card=j+3,low=min(s[j][0]for s in seq)/1024,med=statistics.median(s[j][0]for s in seq)/1024,
                   high=max(s[j][0]for s in seq)/1024,avg_active=statistics.mean(s[j][1]for s in seq)) for j in [2,3]],
        min_host_available_gib=min(s[1]for s in seq)/1024,shm_free_gib=shutil.disk_usage('/dev/shm').free/2**30,
        ranks=[dict(step=x['step'],allocated_peak=x['allocated'],reserved_peak=x['reserved'],
                cache_hits=x['cache']['warm_batches'],total=x['cache']['batches'],recent=x['cache']['recent_hits'],
                conflicts=x['cache']['conflicts'],med_s=statistics.median(x['step_seconds']),entries=x['cache']['entries'])for x in ranks])
    print(result)
    write(M/'telemetry158.json',result)
if __name__=='__main__':run()
