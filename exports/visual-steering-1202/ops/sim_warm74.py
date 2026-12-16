"""One optional benchmark after a completed sweep, outside scored evaluations.

Compare two distinct workloads in sequential fresh workers vs one resident worker.
Only processes are reused. Every scene, camera and per-seed cache is recreated.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import gc
import inspect
import json
import os
import shutil
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.extend([str(HERE.parents[3]/"ops"),str(Path.home()/"deployment-20261130/dojo-kit-reuse56")])
import sim_trial_queue as s

KEYS = ("seed","member","actions","rgb","state","scores","steps","success","first_success_tick","physics_ticks")
def compare(a,b,n):
    x,y=a['episodes'],b['episodes']
    assert len(x)==len(y)==n
    return {k:sum(row[k]!=other[k] for row,other in zip(x,y)) for k in KEYS}

def pair(route,folder,ranks):
    import sim_bench61 as bench
    import sim_trial_twin as trial
    import sim_profile_build as hook
    import size_eval_episode as sensor
    import size_sort_replay_trial as base
    import size_cpu_planner as cpu
    from types import SimpleNamespace
    source=inspect.getsource(base.worker)
    assert source.count("os.")==source.count("os._exit(0)")==1
    for rank in ranks:
        os.environ["SIM_REPLAY_SHARD"]=str(rank)
        case=folder/str(rank)/"case"
        tic=time.monotonic()
        # Retain all native teardown. Replace just the worker's final process exit.
        with patch.object(base,'os',SimpleNamespace(_exit=lambda code:None)), \
             patch.object(sensor,'Episode',sensor.Episode),patch.object(hook,'create',hook.create), \
             patch.object(base,'replay',base.replay),patch.object(cpu,'STATS',{'calls':0,'fallbacks':0}), \
             patch.object(cpu,'WORKERS',set()):
            if route=="TG":bench.trial(case,True)
            else:trial.run(case,"TE","pool")
        gc.collect()
        stats=s.read(case/"lane-0.json")
        s.save(case/"clock.json",dict(wall=time.monotonic()-tic,setup=stats["setup_seconds"],
            execution=stats["seconds"]-stats["setup_seconds"],seeds=[row["seed"] for row in stats["episodes"]]))
    sys.stdout.flush()
    os._exit(0)

def run(route):
    box=ROOT/route
    box.mkdir()
    card=s.CASES[route][0]
    env=s.environment(card)
    env.update(SIM_BENCH_TRACE='1',SIM_TWIN_TASK='put_object_cabinet')
    if route=='TE':env.update(RPENT_CAPTURE_CAMERAS='policy3')
    env['PYTHONPATH']=str(HERE)+os.pathsep+env.get('PYTHONPATH','')+os.pathsep+str(s.B/'ops')
    def launch(label,ranks):
        folder=box/label
        for i in ranks:
            case=folder/str(i)/'case'
            case.mkdir(parents=True)
            if route=="TG":
                shutil.copyfile(ROOT.parent/'accel59/width/TG'/str(i)/'group.npz',case.parent/'group.npz')
        start=time.monotonic()
        log=folder/('run'+str(ranks[0])+'.log')
        s.bound([s.AP,'-Bu',__file__,'pair',route,folder,*ranks],env,s.B/'rpent',log,600*len(ranks),card)
        return dict(wall=time.monotonic()-start,peak=s.read(log.with_suffix('.memory.json'))['sampled_card_peak_mib'])
    try:
        single=[launch('new',[i]) for i in (0,1)]
        hot=launch('resident',[0,1])
        diff=[];timing={}
        for n in ("new","resident"):
            timing[n]=[s.read(box/n/str(i)/"case/clock.json") for i in (0,1)]
            assert set(timing[n][0]['seeds']).isdisjoint(timing[n][1]['seeds'])
        for i in (0,1):
            diff.append(compare(*(s.read(box/n/str(i)/'case/lane-0.json') for n in ('new','resident')),
                                8 if route=='TG' else 12))
        elapsed=sum(j['wall'] for j in single)
        result=dict(cold=single,resident=hot,relative_saved=1-hot['wall']/elapsed,
                    exact=not any(sum(r.values())for r in diff),mismatches=diff,rounds=timing)
    except Exception:
        result=dict(error=traceback.format_exc())
    s.save(box/'result.json',result)
    return result

def main():
    if len(sys.argv)>1 and sys.argv[1]=='pair':
        pair(sys.argv[2],Path(sys.argv[3]),list(map(int,sys.argv[4:])))
    elif sys.argv[1:]==['check']:
        assert s.CASES['TE'][0]==5 and s.CASES['TG'][0]==6
        for i in range(2):
            assert (ROOT.parent/'accel59/width/TG'/str(i)/'group.npz').is_file()
        for card in (5,6):
            env=s.environment(card)
            assert int(env['CUDA_VISIBLE_DEVICES'])==card
            assert s.read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==card
        print('preflight ok')
    elif sys.argv[1:]==['run']:
        if not (ROOT/'once.json').is_file():return
        receipt=s.read(ROOT.parents[1]/'cabinet-priority/controlled-73/complete.json')
        assert len(receipt)==15
        (ROOT/'once.json').rename(ROOT/'started.json')
        with ThreadPoolExecutor(2)as pool:
            results=dict(zip(('TG','TE'),pool.map(run,('TG','TE'))))
        s.save(ROOT/'complete.json',results)

if __name__=='__main__':main()
