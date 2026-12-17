"""Independent two-wave native TG benchmark. 'archive' never opens a GPU."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, os, shutil, sys, time

from sim_four91 import HOME, SRC, stage_twin, twin_env
from sim_cpu79 import save

def read(path):
    return json.loads(path.read_bytes())

def rank(i, wave):
    return (i + wave) % 4

def pair(box, i, waves, dry=False):
    import faulthandler
    faulthandler.enable()
    sys.path.insert(0, str(box.parent/'src'))
    import sim_warm74 as warm
    folder=box/str(i)
    ranks=[rank(i,w) for w in waves]
    if dry:
        # Exercise actual entry point, imports, iteration and barriers. No simulator.
        import sim_bench61
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        def replay_ledger(case, share):
            key = int(os.environ['SIM_REPLAY_SHARD'])
            assert key==int(case.parent.name) and share
            src=HOME/'accel65/TG96'/str(key)/'case'
            shutil.copyfile(src/'lane-0.json',case/'lane-0.json')
        sim_bench61.trial=replay_ledger
    original=warm.s.save
    def at_boundary(path, record):
        original(path,record)
        if path.name=='clock.json' and len(ranks)==2 and path.parent.parent.name==str(ranks[0]):
            # All groups finish wave 0 before starting the next seed.
            save(folder/'ready', {'time':time.monotonic()})
            deadline=time.monotonic()+1500
            while not all((box/str(j)/'ready').is_file()for j in range(12)):
                if (box/'failed').exists():raise RuntimeError('a peer exited')
                if time.monotonic()>deadline:raise TimeoutError('first wave')
                time.sleep(.1)
    warm.s.save=at_boundary
    warm.pair('TG',folder,ranks)

def verify(ref,case):
    import numpy as np
    from sim_trial_queue import compare
    diffs=compare('TG',ref,case)
    assert not any(diffs.values()),(case,diffs)
    for m in range(8):
        for k in range(4):
            filename=f'view{m}-{k}.npy'
            assert np.array_equal(np.load(ref/filename),np.load(case/filename)),(case,filename)
    return 8

def stage(out):
    sys.path.insert(0, str(SRC))
    src=stage_twin(out)
    shutil.copyfile(HOME/'accel74/src/sim_warm74.py',src/'sim_warm74.py')
    sys.path.insert(0,str(src))
    sys.path.append(str(Path.home()/'deployment-20261130/dojo-kit-reuse56'))
    import sim_trial_queue as s
    import sim_warm74 as warm
    import sim_bench61 as bench
    assert warm.s is s and (src/'sim_bench61.py').resolve()==Path(bench.__file__).resolve()
    assert not os.environ.get('SIM_PAIR_TE')
    return s

def run(out,mode):
    import numpy as np
    import hashlib
    s=stage(out)
    env=twin_env(s,'TG')
    dry=mode=='check'
    if dry:
        from sim_live79 import cpu_env
        env=dict(cpu_env(),SIM_BENCH_TRACE='1',SIM_TWIN_TASK='put_object_cabinet')
    env['PYTHONPATH']=str(out/'src')+os.pathsep+env['PYTHONPATH']
    def case(name,i,w):return out/name/str(i)/str(rank(i,w))/'case'
    plans=[('cold0',[0]),('resident',[0,1]),('cold1',[1])]
    if mode in ('resident','check'):plans=[('resident',[0,1])]
    schedule=[]
    for name,waves in plans:
        for i in range(12):
            for wave in waves:
                k=rank(i,wave)
                d=case(name,i,wave)
                d.mkdir(parents=True)
                tape=d.parent/'group.npz'
                shutil.copyfile(HOME/'accel59/width/TG'/str(k)/'group.npz',tape)
                original=HOME/'accel70/tg32'/str(k)/'case'
                rows=read(original/'lane-0.json')['episodes']
                with np.load(tape) as data:
                    assert len(rows)==len(data['noise'])==8
                    assert len(set(map(int,data['noise'])))==8
                    for row,act in zip(rows,data['actions'],strict=True):
                        assert act.shape==(50,14) and hashlib.sha256(act.tobytes()).hexdigest()==row['actions']
                schedule.append([name,i,wave,k,rows[0]['seed']])
    assert len(schedule)==sum(12*len(w)for _,w in plans) and all(rank(i,0)!=rank(i,1)for i in range(12))
    save(out/'schedule.json',schedule)
    if mode=='archive':
        rows=sum(verify(HOME/'accel70/tg32'/str(i%4)/'case',HOME/'accel65/TG96'/str(i)/'case') for i in range(12))
        return dict(schedule_rows=len(schedule),historical_native_episodes=rows,
                    rgb_triplets=rows*4,groups_per_wave=12,unique_groups=4,workers=12)
    def launch(name,waves):
        def lane(i):
            log=out/name/str(i)/'runner.log'
            cmd=[s.AP,'-Bu',Path(__file__).resolve(),'ledger' if dry else 'pair',out/name,i,*waves]
            try:
                if dry:
                    import subprocess
                    with log.open('xb') as f:
                        subprocess.run(list(map(str,cmd)),env=env,cwd=s.B/'rpent',stdout=f,stderr=subprocess.STDOUT,check=True,timeout=150)
                    return None
                s.bound(cmd,env,s.B/'rpent',log,1500*len(waves),6)
                return s.read(log.with_suffix('.memory.json'))['sampled_card_peak_mib']
            except Exception:
                (out/name/'failed').touch()
                raise
        start=time.monotonic()
        with ThreadPoolExecutor(12)as pool:peaks=list(pool.map(lane,range(12)))
        elapsed=time.monotonic()-start
        timing=dict(wall_s=elapsed,peak_mib=max((p for p in peaks if p is not None),default=None))
        if len(waves)==2:
            split=max(read(out/name/str(i)/'ready')['time'] for i in range(12))-start
            assert 0 < split < elapsed
            timing.update(first_s=split,second_s=elapsed-split)
        return timing
    timing={name:launch(name,waves) for name,waves in plans}
    save(out/'timing.json',timing)
    # Every lane in wave two rotates to the next seed; pair to the corresponding archived lane.
    total=0
    for i in range(12):
        for w in (0,1):
            ref=HOME/'accel65/TG96'/str((i+w)%12)/'case'
            cand=case('resident',i,w)
            clock=read(cand/'clock.json')
            assert clock['seeds']==[read(ref/'lane-0.json')['episodes'][0]['seed']]*8
            if dry:
                assert not any(s.compare('TG',ref,cand).values())
                total+=8
            else:
                total+=verify(ref,cand)
    result=dict(verified=total,source='archived ledger' if dry else 'live native',
                historical_rgb_triplets_checked=0 if dry else total*4,timing=timing)
    if mode=='native':
        result['fresh_verified']=sum(verify(case(f'cold{w}',i,w),case('resident',i,w))for i in range(12) for w in (0,1))
        result['saved']=1-timing['resident']['wall_s']/(timing['cold0']['wall_s']+timing['cold1']['wall_s'])
    return result

if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ('pair','ledger'):
        pair(Path(sys.argv[2]),int(sys.argv[3]),list(map(int,sys.argv[4:])),mode=='ledger')
    else:
        assert mode in ('archive','native','resident','check')
        out=HOME/'accel79'/f'tg94-{mode}-{time.time_ns()}'
        print(out,flush=True)
        result=run(out,mode)
        save(out/'result.json',result)
        print(out.name,result)
