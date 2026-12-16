"""Warm CPU lane timings for native target writes. Control path only, no Kit."""
from pathlib import Path
import json,sys,time,torch,statistics
import multiprocessing as mp
from sim_motor88 import implementation,observations,rollout,S

def worker(conn,route,k):
    try:
        torch.set_num_threads(1)
        runtime=implementation(route=='DG')
        cmd=observations(route,k,False)
        orig=rollout(runtime,cmd,'reference')
        for test in ('motor','shape-motor'):
            assert orig['digest']==rollout(runtime,cmd,test)['digest']
        sparse=observations(route,k,True)
        ref=rollout(runtime,sparse,'reference',stress=True)
        assert ref['digest']==rollout(runtime,sparse,'motor',stress=True)['digest']
        log=json.loads((S/'accel67'/route/str(k)/'case/worker/measurement.json').read_bytes())
        prev=log['totals']['action_seconds']-sum(log['operations'][k]for k in ('physics','reward','termination'))
        conn.send(dict(cases=[orig,ref],original_control_plus_other_s=prev))
        while True:
            op=conn.recv()
            if op=='exit':return
            ans=rollout(runtime,cmd,op,check=False)
            conn.send(ans['seconds'])
    finally:
        conn.close()

def test(dest,route,workers):
    ctx=mp.get_context('spawn')
    pipes=[]
    procs=[]
    result=dict(sessions=workers,width=8 if route=='DE' else 16,stages={})
    try:
        for k in range(workers):
            a,b=ctx.Pipe()
            job=ctx.Process(target=worker,args=(b,route,k))
            job.start()
            b.close()
            pipes.append(a)
            procs.append(job)
        def gather():
            values=[]
            for p in pipes:
                if not p.poll(180):raise TimeoutError('control worker')
                values.append(p.recv())
            return values
        result['compare']=gather()
        for idx,active in enumerate(((2 if route=='DE'else 4),workers)):
            trials=[]
            for mode in ['reference','motor','motor','reference']*2:
                t=time.perf_counter()
                for p in pipes[:active]:p.send(mode)
                values=[p.recv()for p in pipes[:active]]
                trials.append(dict(mode=mode,elapsed=time.perf_counter()-t,per_worker=values))
            agg={m:statistics.median(a['elapsed']for a in trials if a['mode']==m)for m in ('reference','motor')}
            result['stages'][str(active)]=dict(ticks=500,medians=agg,runs=trials)
            print(route,active,agg,flush=True)
            (dest/(route+'.json')).write_text(json.dumps(result))
    finally:
        for p in pipes:
            try:p.send('exit')
            except OSError:pass
        for j in procs:
            j.join(30)
            if j.is_alive():j.terminate();j.join()
        assert all(t.exitcode==0 for t in procs)

if __name__=='__main__':
    root=Path(sys.argv[1])
    root.mkdir()
    for k,count in [('DG',6),('DE',7)]:test(root,k,count)
    (root/'complete.json').write_text(json.dumps(dict(ok=True)))
