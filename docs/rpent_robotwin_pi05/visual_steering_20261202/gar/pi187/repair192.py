"""Reuse the validated replay collector for failures that survive review changes."""
import sys,os,fcntl,subprocess
import recover188 as r
from cpu import AP,B,cfg
r.D=r.H/'recover192'
r.mid=r.H/'pi187/mid100'
r.raw=r.H/'astra187/v2/serial187/learn188-dev192-brief'
r.key=lambda t,s:f'pi192-{t}-{s}'
reg=r.mid.parent/'prompt192'
def pick():
    old={(o['t'],o['seed']) for o in r.read(r.H/'recover188/frozen.json')['items']}
    out=[];prior=[];later=[]
    for a in r.read(reg/'audit.json'):
        k=(a['task'],a['seed'])
        if a['mode']!='unresolved' or 'brief'not in a or a['brief']['success']:continue
        if any(a.get(tag,{}).get('success') for tag in ('refine','anchor','repeat')):continue
        if k in old:prior.append(k);continue
        if any((reg/(tag+'.ready')).exists() and (f'{k[0]}-{k[1]}-pi' in r.read(reg/(tag+'.json'))) and tag not in a for tag in ('refine','anchor','repeat')):
            later.append(k);continue
        out.append(k)
    return dict(keys=out,prior=prior,pending=later)
def tasks():
    return r.read(r.D/'keys.json')['keys']
r.tasks=tasks
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='check':print(pick())
    elif mode=='worker':
        try:r.worker();os._exit(0)
        except BaseException:r.traceback.print_exc();os._exit(1)
    elif mode=='collect':r.collect()
    elif mode in ('first','run'):
        env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        (r.D/'candidate').mkdir(parents=True,exist_ok=True)
        (r.D/'trials').mkdir(exist_ok=True)
        with (r.D/'lock').open('a+')as lk:
            fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
            entry=pick()
            assert entry['keys'] and (mode=='first' or not entry['pending'])
            if (r.D/'keys.json').is_file():
                assert set(map(tuple,r.read(r.D/'keys.json')['keys']))<=set(entry['keys'])
            assert not (r.D/'frozen.json').exists()
            r.save(r.D/'keys.json',entry)
            jobs=[]
            for i in range(min(5,len(tasks()))):
                with (r.D/f'cpu{i}.log').open('ab')as fp:
                    jobs.append(subprocess.Popen([AP,'-Bu',__file__,'worker'],cwd=B/'rpent',env=env,
                        stdout=fp,stderr=fp,stdin=subprocess.DEVNULL))
            r.save(r.D/'pids.json',[v.pid for v in jobs])
            print([v.wait()for v in jobs])
            if mode=='run':r.collect()
    else:raise ValueError(mode)
