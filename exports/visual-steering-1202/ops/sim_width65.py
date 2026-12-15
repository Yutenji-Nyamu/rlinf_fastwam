"""Whole wave capacity sweep. Repeat identical tapes to keep the amount of simulated work comparable."""
import concurrent.futures as cf
from pathlib import Path
import sys, time, os, shutil, json, traceback
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.extend([str(HERE.parents[3]/'ops'),str(Path.home()/'deployment-20261130/dojo-kit-reuse56')])
import sim_trial_queue as s

def wave(root,key,n,label):
    card=s.CASES[key][0]
    old=root.parent/'accel60'/key/'repeat'
    deck=root.parent/'accel59/width'/key
    dest=root/label
    dest.mkdir()
    def arm(i):
        rank=i%(2 if key=='DE' else 4)
        case=dest/str(i)/'case'
        case.mkdir(parents=True)
        tape='group.npz' if key=='TG' else 'tape.npz'
        shutil.copyfile(deck/str(rank)/tape,case.parent/tape)
        t=time.monotonic()
        if key=='TG':
            env=s.environment(card)
            env.update(SIM_BENCH_TRACE="1",SIM_REPLAY_SHARD=str(rank),SIM_TWIN_TASK="put_object_cabinet")
            env['PYTHONPATH']+=os.pathsep+str(s.B/"ops")
            log=case/'run.log'
            s.bound([s.AP,"-Bu",HERE/"sim_bench61.py",case,"display"],env,s.B/"rpent",log,1500,card)
            rec=s.read(case/'lane-0.json')
            report=dict(setup=rec['setup_seconds'],execute=rec['seconds']-rec['setup_seconds'])
            baseline=root.parent/'accel61/tg32'/str(rank)/'case'
            report['diff_shared']=s.compare(key,baseline,case)
            report['diff_original']=s.compare(key,old/str(rank)/'case',case)
        else:
            log=case/'native.log'
            extra=['accel61/two8/0/cache','accel61/two8/1/cache','accel61/one16/0/cache','accel61/policy3/0/cache','accel64/live64/0/cache']
            limit=2 if key=='DE' else 4
            cache=(old/str(rank)/'cache').resolve() if i<limit else (root.parent/extra[i-limit]).resolve()
            assert cache.is_dir()
            (case.parent/'cache').symlink_to(cache)
            s.dojo(case,key,'short_static' if label.endswith('short') else 'ref',card,shard=rank)
            rec=s.read(case/'worker/measurement.json')
            report=dict(setup=rec['reset_s'],execute=rec['step_s'],nested=rec['reset_nested'])
            ref=old/str(rank)/'case'
            report['diff_original']=s.compare(key,ref,case)
            with np.load(ref/'worker/observations.npz')as u,np.load(case/'worker/observations.npz')as v:
                report['max_center_mm']=float(np.max(abs(v['50_poses'][...,:3]-u['50_poses'][...,:3]))*1000)
        report.update(task=key,rank=rank,process=i,wall=time.monotonic()-t,peak=s.read(log.with_suffix('.memory.json'))['sampled_card_peak_mib'])
        s.save(case.parent/'stats.json',report)
        return report
    t=time.monotonic()
    with cf.ThreadPoolExecutor(n)as pool:
        rows=list(pool.map(arm,range(n)))
    elapsed=time.monotonic()-t
    summary=dict(seconds=elapsed,peak_mib=max(r['peak'] or 0 for r in rows),width=n*(16 if key=='DG' else 8),rows=rows)
    print(time.ctime(),label,elapsed,summary['peak_mib'],flush=True)
    s.save(dest/'result.json',summary)
    return summary

def safe(job,*a):
    try:return job(*a)
    except Exception:traceback.print_exc()


def policy(root):
    env=s.environment(6)
    env.update(SIM_TWIN_TASK="put_object_cabinet")
    env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    s.bound([s.setting('--pi05-python'),'-Bu',HERE/'sim_policy65.py',root],env,s.B/'rpent',root/'policy.log',1400,6)

if __name__=='__main__':
    root=Path(sys.argv[1])
    print(time.ctime(),'TG96 with actor, DE56',flush=True)
    with cf.ThreadPoolExecutor(3) as pool:
        tg=pool.submit(safe,wave,root,'TG',12,'TG96')
        de=pool.submit(safe,wave,root,'DE',7,'DE56')
        pi=pool.submit(safe,policy,root)
        tg.result();de.result();pi.result()
    print(time.ctime(),'wide trials completed',flush=True)
    if (HERE/'sim_next65.py').exists():
        from sim_next65 import follow
        safe(follow,root)
