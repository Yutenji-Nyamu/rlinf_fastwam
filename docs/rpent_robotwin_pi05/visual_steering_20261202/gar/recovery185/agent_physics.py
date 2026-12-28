"""Offline paired physics for 182-mid blinded review. No policy, rendering or future suffix.

From m/recovery185: rob -Bu agent_physics.py --smoke
                    rob -Bu agent_physics.py --jobs 4 [--results /path/to/results.json]
The launcher reuses cpu.py's AP and CPU environment. Each worker owns disjoint (seed, start)
pairs. An unfinished proposal is censored at 160, even for scenes originally solved later.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
PI = HERE.parent.parent/'handoff182/pi185'
TOL = 1e-5


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    tmp = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    tmp.replace(path)


def groups(results):
    if not results:
        return {(871, t): [] for t in (0, 160)}
    report = read(results)
    check(report['paired'] == len(report['rows']), 'incomplete results.json')
    output = {}
    for i, row in enumerate(report['rows']):
        k = row['seed'], row['start']
        check(k[1] in (0, 160) and row['source'] in ('strict', 'split', 'compact')
              and row['model'] in ('pear', 'fast'), 'unexpected row ' + str(i))
        output.setdefault(k, []).append(dict(index=i, **row))
    return output


def load_scene(sim, ar, seed, start):
    p = ar.MID/'autonomous/100000/0/5'/str(seed)
    meta = read(p/'result.json')
    bank = sim.bank(0)
    row = bank['by_seed'][str(seed)]
    check(meta['checkpoint'] == ar.REV and meta['task'] == 'put_object_cabinet'
          and meta['seed'] == seed and meta['channel'] == 5 and not meta['errors']
          and not (p/'reaction.jsonl').read_bytes().strip()
          and meta['scenes'] == bank['sha256'] and meta['text'] == row['text'], 'mid182 identity')
    k = start//160
    n = meta['steps']
    call = meta['calls'][k]
    end = min(n, start+160)
    check(call['start'] == start < end == call['end'] and call['raw'] == [k, k+1], 'call interval')
    with np.load(p/'tape.npz', allow_pickle=False) as tape:
        arrays = {name:tape[name] for name in ('states','world','commands','raw')}
    for name, x in arrays.items():
        check(sim.digest(x) == meta['hashes'][name] and np.isfinite(x).all(), 'bad tape '+name)
    raw = arrays['raw']
    check(raw.shape == (len(meta['calls']),160,14)
          and np.array_equal(raw.reshape(-1,14)[:n], arrays['commands'])
          and len(arrays['world']) == len(arrays['states']) == n+1, 'tape is not autonomous')
    return dict(seed=seed, start=start, row=row, meta=meta, end=end, original=raw[k], **arrays)


def load_edit(results, ar, item, trial):
    matches = []
    for p in (results.parent/item['source']).glob(item['model']+'-*.json'):
        r = read(p)
        if all(r.get(k) == item[k] for k in ('seed','model','start','original_max_error','goals')):
            matches.append((p,r))
    check(len(matches) == 1, 'matched %d sidecars for row %d' % (len(matches),item['index']))
    p, record = matches[0]
    req = record['request']
    prior = trial['meta']['events'][item['start']//160]['request']
    check(record['checkpoint'] == ar.REV and item['original_max_error'] == 0
          and p.stem == item['model']+'-'+record['key']
          and dict(req,gar=prior['gar']) == prior and req['gar']['phase']=='repair',
          'invalid replay identity '+p.stem)
    with np.load(p.with_suffix('.npz'), allow_pickle=False) as z:
        check(np.array_equal(z['baseline'], trial['original']), 'baseline differs from original raw')
        edited = z['edited']
    check(edited.shape == (160,14) and np.isfinite(edited).all(), 'bad edited actions')
    return record['key'], edited


def trace(sim, ep):
    # Same observables and order as rollout182.trace, without importing its renderer.
    st = sim.state(ep)
    q = np.concatenate([st[k] for k in ('qpos_target14','arm_qpos_real12','left_tcp_pose','right_tcp_pose')])
    w = np.stack([ep.task.object.get_pose().p,ep.task.cabinet.get_functional_point(0)[:3]])
    return q,w


def metrics(q,w,start):
    obj, tray = w[start:,0].astype(float)*1000, w[start:,1].astype(float)*1000
    lift = obj[:,2] - 1000*float(w[0,0,2])
    gap = np.linalg.norm(obj[:,:2]-tray[:,:2],axis=1)
    tcp = np.linalg.norm(obj-q[start:,26:29]*1000,axis=1)
    pull = 1000*float(w[0,1,1])-tray[:,1]
    mm = lambda x:round(float(x),3)
    return dict(lift_start_mm=mm(lift[0]),lift_max_mm=mm(lift.max()),lift_end_mm=mm(lift[-1]),
                rose_mm=mm(lift.max()-lift[0]),lifted_33mm=bool(lift.max()>=33),
                drawer_xy_min_mm=mm(gap.min()),drawer_xy_end_mm=mm(gap[-1]),
                drawer_pull_end_mm=mm(pull[-1]),left_tcp_min_mm=mm(tcp.min()),
                left_tcp_end_mm=mm(tcp[-1]),left_open_end=round(float(q[-1,6]),5))


def replay(sim, tr, proposal, baseline, dest):
    start, seed = tr['start'], tr['seed']
    row, meta = tr['row'], tr['meta']
    ep = sim.make(0,seed,row['episode_info'])
    try:
        task = ep.task
        check(task.get_info()==row['episode_info'] and task.step_lim==meta['limit'], 'reset metadata')
        ep.env.set_task_language(row['text'])
        logs = [trace(sim,ep)]

        def verify(phase):
            n = len(logs)
            qs, ws = map(np.asarray, zip(*logs))
            dq = float(np.max(abs(qs-tr['states'][:n])))
            dw = float(np.max(abs(ws-tr['world'][:n])))
            check(dq <= TOL and dw <= TOL, f'{phase} through {n-1}: state={dq:g}, world={dw:g}')
            return dict(state_max_abs=dq,world_max_abs_m=dw)

        def play(actions):
            for a in actions:
                if task.eval_success or len(logs)-1>=task.step_lim:
                    break
                task.take_action(np.array(a,dtype=np.float64),action_type='qpos')
                logs.append(trace(sim,ep))
                check(task.take_action_cnt==len(logs)-1, 'command counter mismatch')

        verify('initial')
        play(tr['commands'][:start])
        check(len(logs)==start+1 and not task.eval_success,'prefix ended early')
        prefix_error = verify('prefix')
        play(proposal)  # Deliberately no access to the subsequent command suffix.
        n = len(logs)-1
        success = bool(task.eval_success)
        error = None
        if baseline:
            expected = bool(meta['success'] and tr['end']==meta['steps'])
            check(n==tr['end'] and success==expected,
                  f'baseline endpoint {(n,success)} != recorded {(tr["end"],expected)}')
            error = verify('baseline')
        check(success or n==min(start+160,task.step_lim), 'incomplete segment')
        q,w = map(np.asarray,zip(*logs))
        check(np.isfinite(q).all() and np.isfinite(w).all(), 'nonfinite state')
        for _ in range(200):
            task.scene.step()
        after = bool(task.check_success())
        qa,wa = trace(sim,ep)
        np.savez_compressed(dest, prefix=tr['commands'][:start], executed=proposal[:n-start],
                            states=q,world=w,settled_state=qa,settled_world=wa)
        return dict(end=n, executed=n-start, success=success, after_200=after, stable=success and after,
                    stop='success' if success else ('limit' if n==task.step_lim else 'segment'),
                    prefix_error=prefix_error, baseline_error=error, local=metrics(q,w,start),
                    trace=dest.name)
    finally:
        sim.close(ep)


def evaluate(sim, ar, results, out, pair, items):
    seed, start = pair
    name = f'{seed}-{start}'
    group = dict(seed=seed,start=start,edits=[])
    try:
        tr = load_scene(sim,ar,seed,start)
        group.update(original_success=tr['meta']['success'],original_steps=tr['meta']['steps'],
                     tape_hashes=tr['meta']['hashes'])
        group['baseline'] = replay(sim,tr,tr['original'],True,out/(name+'-base.npz'))
    except Exception as exc:
        group['error'] = repr(exc)
        traceback.print_exc()
    for item in items:
        edit = item.copy()
        group['edits'].append(edit)
        if 'error' in group:
            edit['error'] = 'baseline invalid: '+group['error']
            continue
        try:
            key, act = load_edit(results,ar,item,tr)
            edit['key'] = key
            dest = out/(name+'-'+str(item['index'])+'-'+item['source']+'-'+item['model']+'.npz')
            edit['edited'] = replay(sim,tr,act,False,dest)
            edit['stable_delta'] = int(edit['edited']['stable'])-int(group['baseline']['stable'])
        except Exception as exc:
            edit['error'] = repr(exc)
            traceback.print_exc()
    save(out/(name+'.json'),group)


def worker(results,out,rank,jobs):
    global np
    import numpy as np
    import rebuild as sim
    import agent_replay185 as ar
    from sim_cpu79 import prepare_physics
    os.nice(10)
    prepare_physics()
    sim.init()
    for i,(pair,items) in enumerate(groups(results).items()):
        if i%jobs != rank:
            continue
        with open(os.devnull,'w') as f,contextlib.redirect_stdout(f):
            evaluate(sim,ar,results,out,pair,items)
        print('processed',pair,len(items),flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group()
    options.add_argument('--smoke',action='store_true')
    options.add_argument('--results',type=Path)
    cli.add_argument('--jobs',type=int,default=2)
    cli.add_argument('--worker',type=int,help=argparse.SUPPRESS)
    args = cli.parse_args()
    check(args.jobs>0, 'jobs must be positive')
    results = None if args.smoke else args.results or max(PI.glob('review-replay-*/results.json'),default=None)
    if not results and not args.smoke:
        cli.error('no replay results yet, use --smoke')
    if results:
        results = results.resolve()
    out = results.parent/'physics' if results else PI/'review-physics-smoke'
    if args.worker is not None:
        try:
            worker(results,out,args.worker,args.jobs)
            os._exit(0)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    from cpu import AP, B, cfg
    tic = time.monotonic()
    pairs = groups(results)
    jobs = min(args.jobs,len(pairs))
    out.mkdir(parents=True,exist_ok=True)
    opts = ['--smoke'] if args.smoke else ['--results',str(results)]
    processes = []
    for i in range(jobs):
        cmd = [AP,'-Bu',str(HERE/'agent_physics.py'),*opts,'--worker',str(i),'--jobs',str(jobs)]
        processes.append(subprocess.Popen(cmd,cwd=B/'rpent',env=cfg))
    codes = [p.wait() for p in processes]
    check(not any(codes),'worker failure '+repr(codes))
    rows = [read(out/f'{s}-{t}.json') for s,t in pairs]
    edits = [e for row in rows for e in row['edits']]
    bad = sum('error' in r for r in rows)+sum('error' in e for e in edits)
    report = dict(source=str(results) if results else 'smoke', scope='one proposal only, no continuation',
                  tolerance=TOL, settled_steps=200, baselines=len(rows), proposals=len(edits),
                  paired=sum('edited' in e for e in edits), errors=bad, seconds=round(time.monotonic()-tic,2))
    save(out/'summary.json',dict(**report,rows=rows))
    print(out/'summary.json',report,flush=True)
    return int(bad>0)


if __name__=='__main__':
    sys.exit(main())
