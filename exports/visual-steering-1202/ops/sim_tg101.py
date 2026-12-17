"""Isolate SAPIEN resource clearing on two native drawer TG waves (GPU 6).
Examples: control 1, defer 1 --reference /path/to/control/result.json,
defer 12 --reference /path/to/tg94-resident-.../result.json. Selftest is CPU-only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
import time
from unittest.mock import patch


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def counts():
    return dict(requests=0, executed=0, deferred=0, clear_s=0.0, offload_s=0.0)


def instrument(ep, rec, defer):
    """Only intercept the render call during this physical environment's offload."""
    env = ep.env
    fn = ep.task.close_env.__func__
    module = sys.modules[fn.__module__]
    original = env.offload
    clear = module.sapien_clear_cache
    assert 'offload' not in vars(env) and 'sapien_clear_cache' in fn.__code__.co_names
    assert fn.__globals__ is vars(module)

    def render_clear(*args, **kwargs):
        rec['requests'] += 1
        if defer:
            rec['deferred'] += 1
            return
        t = time.monotonic()
        out = clear(*args, **kwargs)
        rec['executed'] += 1
        rec['clear_s'] += time.monotonic()-t
        return out

    def offload(*args, **kwargs):
        # Offload is sequential after the physical worker threads have joined.
        del env.offload
        start = time.monotonic()
        with patch.object(module, 'sapien_clear_cache', render_clear):
            result = original(*args, **kwargs)
        rec['offload_s'] += time.monotonic()-start
        return result
    env.offload = offload
    return ep


def pair(box, i, groups, mode):
    import faulthandler
    faulthandler.enable()
    sys.path.insert(0, str(box.parent/'src'))
    import sim_warm74 as warm
    import sim_profile_build as hook
    from sim_twin94_native import rank
    folder = box/str(i)
    ranks = [rank(i,w) for w in (0,1)]
    factory, write = hook.create, warm.s.save
    logs = [counts(), counts()]

    def watched(*args, **kwargs):
        wave = ranks.index(int(os.environ['SIM_REPLAY_SHARD']))
        return instrument(factory(*args, **kwargs), logs[wave], mode=='defer' and wave==0)

    def boundary(path, record):
        write(path, record)
        if path.name!='clock.json':
            return
        wave = ranks.index(int(path.parent.parent.name))
        rec = logs[wave]
        save(path.parent/'clear.json', rec)
        skip = 8 if mode=='defer' and wave==0 else 0
        assert (rec['requests'], rec['executed'], rec['deferred'])==(8,8-skip,skip),rec
        if wave==0:
            save(folder/'ready', dict(time=time.monotonic()))
            deadline = time.monotonic()+1500
            while not all((box/str(j)/'ready').is_file() for j in range(groups)):
                if (box/'failed').exists():
                    raise RuntimeError('Peer exited')
                if time.monotonic()>deadline:
                    raise TimeoutError('First TG wave')
                time.sleep(.1)

    hook.create = watched
    warm.s.save = boundary
    warm.pair('TG', folder, ranks)


def measure(root, groups):
    from sim_twin94_native import rank
    fields = ('wall', 'setup', 'execution', 'display_estimate', 'physical_setup', 'teardown_other')
    waves = []
    for w in (0,1):
        rows = []
        for i in range(groups):
            case = root/'resident'/str(i)/str(rank(i,w))/'case'
            ck = read(case/'clock.json')
            parts = list(map(json.loads,(case/'build.jsonl').read_bytes().splitlines()))
            assert len(parts)==8
            physical = sum(t['wall'] for t in parts)
            row = {k:ck[k] for k in fields[:3]}
            row.update(seed=ck['seeds'][0], physical_setup=physical,
                       display_estimate=ck['setup']-physical,
                       teardown_other=ck['wall']-ck['setup']-ck['execution'])
            if (case/'clear.json').exists():
                row.update(read(case/'clear.json'))
            rows.append(row)
        agg = dict(phase_mean={k:mean(r[k] for r in rows) for k in fields},rows=rows)
        if 'requests' in rows[0]:
            agg['clear_totals'] = {k:sum(r[k] for r in rows) for k in counts()}
        waves.append(agg)
    return waves


def run(mode, groups, reference):
    import numpy as np
    import sim_twin94_native as base
    home = base.HOME
    out = home/'accel79'/f'tg101-{mode}-{groups}-{time.time_ns()}'
    print(out,flush=True)
    s = base.stage(out)
    env = base.twin_env(s,'TG')
    assert s.CASES['TG'][0]==6
    env['PYTHONPATH'] = str(out/'src')+os.pathsep+env['PYTHONPATH']
    old = None
    if reference:
        ref = Path(reference).resolve()
        old = read(ref)
        assert old['source']=='live native' and old['verified']==groups*16
        assert old.get('mode','control')=='control' and mode=='defer'
        assert 'resident' in old['timing']
    schedule = []
    for i in range(groups):
        for w in (0,1):
            k = base.rank(i,w)
            d = out/'resident'/str(i)/str(k)/'case'
            d.mkdir(parents=True)
            source = home/'accel65/TG96'/str((i+w)%12)/'case'
            tape = d.parent/'group.npz'
            shutil.copyfile(home/'accel59/width/TG'/str(k)/'group.npz',tape)
            rows = read(source/'lane-0.json')['episodes']
            with np.load(tape) as data:
                assert len(rows)==len(set(map(int,data['noise'])))==8
                for row,act in zip(rows,data['actions'],strict=True):
                    assert act.shape==(50,14) and hashlib.sha256(act.tobytes()).hexdigest()==row['actions']
            schedule.append(['resident',i,w,k,rows[0]['seed']])
    save(out/'schedule.json',schedule)
    if old is not None:
        original = [r for r in read(ref.parent/'schedule.json') if r[0]=='resident']
        assert original==schedule

    def launch(i):
        log = out/'resident'/str(i)/'runner.log'
        cmd = [s.AP,'-Bu',Path(__file__).resolve(),'_pair',out/'resident',i,groups,mode]
        try:
            s.bound(cmd,env,s.B/'rpent',log,3000,6)
            return read(log.with_suffix('.memory.json'))['sampled_card_peak_mib']
        except Exception:
            (out/'resident/failed').touch()
            raise

    start = time.monotonic()
    with ThreadPoolExecutor(groups) as pool:
        peaks = list(pool.map(launch,range(groups)))
    elapsed = time.monotonic()-start
    split = max(read(out/'resident'/str(i)/'ready')['time'] for i in range(groups))-start
    assert 0 < split < elapsed
    timing = dict(wall_s=elapsed,first_s=split,second_s=elapsed-split,
                  peak_mib=max((p for p in peaks if p is not None),default=None))
    result = dict(mode=mode, groups=groups, source='live native', timing={'resident':timing},
                  waves=measure(out,groups),verified=0, historical_rgb_triplets_checked=0)
    save(out/'timing.json',result)
    live = compared = 0
    for _,i,w,k,seed in schedule:
        case = Path('resident')/str(i)/str(k)/'case'
        assert read(out/case/'clock.json')['seeds']==[seed]*8
        source = home/'accel65/TG96'/str((i+w)%12)/'case'
        live += base.verify(source,out/case)
        if old is not None:
            compared += base.verify(ref.parent/case,out/case)
    result.update(verified=live,historical_rgb_triplets_checked=live*4)
    if old is not None:
        before = old['timing']['resident']
        result.update(reference=ref.parent.name,reference_timing=before,
                      reference_verified=compared,reference_rgb_triplets_checked=compared*4,
                      reference_phases=[r['phase_mean'] for r in measure(ref.parent,groups)],
                      saved_fraction=1-elapsed/before['wall_s'],
                      second_saved_fraction=1-timing['second_s']/before['second_s'])
    save(out/'result.json',result)
    print('Timing',timing,'verified',live,'paired',compared,flush=True)
    print('Clears',[r['clear_totals'] for r in result['waves']],flush=True)


def selftest():
    from types import SimpleNamespace
    events = []
    def native():
        events.append('render')
    class Task:
        def close_env(self,clear_cache):
            events.append('scene')
            if clear_cache:
                sapien_clear_cache()
    class Env:
        def offload(self,clear_cache):
            Task().close_env(clear_cache)
            events.extend(('gc','torch'))
    with patch.object(sys.modules[__name__],'sapien_clear_cache',native,create=True):
        for mode in ('control','defer'):
            for wave in (0,1):
                rec = counts()
                skip = mode=='defer' and wave==0
                events.clear()
                for i in range(8):
                    ep = instrument(SimpleNamespace(task=Task(),env=Env()),rec,skip)
                    ep.env.offload(clear_cache=True)
                    assert 'offload' not in vars(ep.env) and sapien_clear_cache is native
                assert events==(['scene','gc','torch'] if skip else ['scene','render','gc','torch'])*8
                assert (rec['requests'],rec['deferred'],rec['executed'])==(8,8*int(skip),8*int(not skip))
                print(mode,wave,rec)


if __name__=='__main__':
    if sys.argv[1:2]==['_pair']:
        pair(Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5])
    elif sys.argv[1:]==['selftest']:
        selftest()
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument('mode',choices=['control','defer'])
        p.add_argument('groups',type=int,choices=[1,12])
        p.add_argument('--reference',type=Path)
        opts = p.parse_args()
        run(opts.mode,opts.groups,opts.reference)
