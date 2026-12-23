"""Read-only short training snapshot, with update and device usage kept separate."""
from switch155 import M,W,G,read,write,sample
from run152 import JOBS
import statistics as s,re,time,os,subprocess
from collections import Counter
def report():
    job=JOBS/'gar154-one'
    log=max(job.glob('launches/*/driver.log'),key=lambda a:a.stat().st_mtime)
    data=log.read_text(errors='replace')
    all_steps={int(i):[float(dt),float(g),float(loss)]for i,dt,g,loss in re.findall(r'(\d+)/80000 [^\r\n]+?time/step=([0-9.]+), time/training=([0-9.]+).*?train/loss=([\d.e+-]+)',data)}
    track=[v[0] for i,v in all_steps.items()if i>min(all_steps)+2 and i%500]
    times=[(i,v[0])for i,v in all_steps.items() if i%500==0 and i>50000]
    rows=[read(job/f'train143-{rank}.json')for rank in (0,1)]
    counts=[sum(k) for k in zip(*(v['channels152']for v in rows))]
    sources={}
    for key in ['style_data152.py','style_cache152.py','train142.py']:
        sources[key]=(G/'train154'/key).read_bytes()==(G/'train152'/key).read_bytes()
    print(rows[0].keys(),counts,flush=True)
    result=dict(last=max(all_steps),raw=counts,steps=[x['step']for x in rows],
                train_allocated_gib=[x['allocated']for x in rows],train_reserved_gib=[x['reserved']for x in rows],
                ordinary=len(track),ordinary_median=s.median(track),ordinary_mean=s.mean(track),last_save=times[-1:],sources=sources,
                save_fraction=sum(v for _,v in times)/sum(v[0]for v in all_steps.values()))
    return result
if __name__=='__main__':
    samples=[]; job=JOBS/'gar154-one'
    k=read(job/'retention118.json')['latest']
    for j in range(275):
        if read(job/'retention118.json')['latest']!=k:break
        samples.append(sample())
        time.sleep(.92)
    out=report()
    out.update(seconds=round(samples[-1][0]-samples[0][0],1),window=time.strftime('%F %T'),n=len(samples),
        gpu_util=[round(s.mean(p[k][1]for p in samples),1)for k in [2,3]],
        gpu_peak_gib=[max(p[k][0]for p in samples)/1024 for k in [2,3]],
        gpu_median_gib=[s.median(p[k][0]for p in samples)/1024 for k in [2,3]],
        host_available_min_gib=min(p[1]for p in samples)/1024,
        capacity_mib=[int(a)for a in subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).split()])
    write(M/'meter157.json',out)
    print(out,flush=True)
