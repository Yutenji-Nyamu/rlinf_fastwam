"""SZ1 fixed-action templates. 'check' prepares all four without starting a simulator."""
import argparse
import hashlib
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from sim_template80 import SRC, harness

HOME = SRC.parent.parent
ROUTES = ('TE', 'TG', 'DE', 'DG')


def twin_env(s, route):
    card = s.CASES[route][0]
    env = s.environment(card)
    scope = s.read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert card == int(scope['physical_gpu']) == int(env['CUDA_VISIBLE_DEVICES'])
    assert scope['marker_path'] == env['LD_PRELOAD']
    env.update(SIM_BENCH_TRACE='1', SIM_TWIN_TASK='put_object_cabinet')
    env['PYTHONPATH'] += os.pathsep + str(s.B/'ops')
    return env


def stage_twin(out, *, fast_gripper=False):
    # Build from the clean capacity runner. The timing experiment in accel71
    # deliberately photographs A-B-B-A at reset, which must NOT run here.
    from sim_initial70 import install
    src = out/'src'
    src.mkdir(parents=True)
    for name in ('sim_trial_twin', 'sim_bench61', 'sim_profile_build', 'sim_trial_queue'):
        shutil.copyfile(HOME/f'accel65/src/{name}.py', src/f'{name}.py')
    shutil.copyfile(SRC/'sim_initial70.py', src/'sim_initial70.py')
    install(src)
    # Only the independent benchmark's worker copy sees this change. Older
    # experiment drivers calling stage_twin directly keep their original controls.
    if fast_gripper:
        target = src/'sim_trial_twin.py'
        body = target.read_text()
        marker = '    method = task.take_action if route == "TE" else task.gen_sparse_reward_data'
        if body.count(marker) != 1:
            raise RuntimeError('Unexpected native control setup')
        shutil.copyfile(Path(__file__).with_name('sim_control110.py'), src/'sim_control110.py')
        target.write_text(body.replace(marker, marker +
                          '\n    import sim_control110\n    sim_control110.install(task.robot)'))
    for f in src.glob('*.py'):
        compile(f.read_bytes(), str(f), 'exec')
    assert 'paired.check(' not in (src/'sim_trial_twin.py').read_text()
    assert 'sim_initial70.attach(task,{})' in (src/'sim_profile_build.py').read_text()
    assert 'sim_initial70.attach(task,cache)' in (src/'sim_bench61.py').read_text()
    return src


def check_twin(s, route):
    import numpy as np
    from sim_trial_twin import BANK, SRC as base
    twin_env(s, route)
    if route == 'TE':
        paths = [base/f'seed-{seed}/input-0000.npz' for seed in s.read(BANK)['seeds'][:48]]
        assert len(paths) == 48 and not any(s.read(SRC.parent/'te.json').values())
        shape = (50, 14)
    else:
        paths = [HOME/f'accel59/width/TG/{i % 4}/group.npz' for i in range(12)]
        records = s.read(SRC.parent/'tg32/result.json')['rows']
        assert len(records) == 4 and all(not any(r['diff_shared'].values()) for r in records)
        shape = (8, 50, 14)
    h = hashlib.sha256()
    seeds = s.read(BANK)['seeds']
    references = [s.read(HOME/f'accel60/{route}/repeat/{k}/case/lane-0.json')['episodes']
                  for k in range(4)]
    for i, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as data:
            actions = data['actions']
            assert actions.shape == shape
            h.update(actions.tobytes())
            for j, vector in enumerate(actions[None] if route == 'TE' else actions):
                rank, member = divmod(i, 12) if route == 'TE' else (i % 4, j)
                episode = references[rank][member]
                assert episode['seed'] == seeds[i if route == 'TE' else rank]
                assert episode['actions'] == hashlib.sha256(vector.tobytes()).hexdigest()
    return dict(workers=4 if route == 'TE' else 12, waves=[48 if route == 'TE' else 96],
                ticks=50, actions_sha256=h.hexdigest(), matched_episodes=48 if route == 'TE' else 96)


def evaluation(s, out):
    env = twin_env(s, 'TE')
    def arm(i):
        case = out/str(i)/'case'
        case.mkdir(parents=True)
        log = case/'run.log'
        s.bound([s.AP, '-Bu', out/'src/sim_trial_twin.py', 'TE', case, 'pool'],
                dict(env, SIM_REPLAY_SHARD=str(i)), s.B/'rpent', log, 1500, 5)
        ref = HOME/'accel60/TE/repeat'/str(i)/'case'
        rec = s.read(case/'lane-0.json')
        return dict(setup=rec['setup_seconds'], execute=rec['seconds']-rec['setup_seconds'],
                    diff_original=s.compare('TE', ref, case),
                    peak=s.read(log.with_suffix('.memory.json'))['sampled_card_peak_mib'])
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(arm, range(4)))
    s.save(out/'result.json', dict(seconds=time.monotonic()-start, width=48, rows=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'run'))
    parser.add_argument('route', nargs='?', choices=ROUTES)
    parser.add_argument('--original-gripper', action='store_true',
                        help='TE or TG only. Use the old gripper calculation for comparison.')
    parser.add_argument('--waves', type=int, choices=(1, 2), default=1,
                        help='Number of TG waves. Two waves reuse the same 12 workers.')
    parser.add_argument('--policy', action='store_true',
                        help='TE only. Both cards, full 192 episodes, placement 25k, B16. '
                             'Release unused policy cache once at the first wave boundary.')
    args = parser.parse_args()
    if args.original_gripper and args.route in ('DE','DG'):
        parser.error('--original-gripper applies to TE and TG')
    fast = not args.original_gripper
    if args.route not in ('DE','DG'):
        print('RoboTwin gripper:', 'active hand' if fast else 'original', flush=True)
    if args.policy:
        if args.route != 'TE' or args.waves != 1:
            parser.error('--policy requires TE and controls its own waves')
        os.environ['SIM_TWIN_TASK'] = 'put_object_cabinet'
        import sim_twin94_cache as policy
        from sim_te109_native import stage
        with TemporaryDirectory(prefix='te111-') as tmp:
            stage(Path(tmp), 'gripper' if fast else 'control')
            if args.mode == 'check':
                from sim_screen81 import location, signature
                signature(policy.TAG, 'recenter')
                result = policy.audit(location(policy.TAG))
                assert result['n'] == 192 and not result['mismatch']
                print('TE policy, release after wave one, historical reference', result)
            else:
                with patch.object(policy.q, 'OPS', Path(tmp)):
                    policy.run('release')
        return
    if args.waves == 2:
        if args.route != 'TG':
            parser.error('--waves 2 requires TG')
        os.environ['SIM_TWIN_TASK'] = 'put_object_cabinet'
        import sim_twin94_native as native
        from sim_cpu79 import save
        out = HOME/f'four91-TG-{time.time_ns()}'
        prepare = args.mode == 'check'
        print(out, flush=True)
        with patch.object(native, 'stage_twin', partial(stage_twin, fast_gripper=fast)):
            result = native.run(out, 'check' if prepare else 'resident')
        result['fast_gripper'] = fast
        save(out/('check.json' if prepare else 'result.json'), result)
        print('TG', result, flush=True)
        return
    if args.mode == 'run' and not args.route:
        parser.error('choose a single route for run')
    sys.path.insert(0, str(SRC))
    os.environ['SIM_TWIN_TASK'] = 'put_object_cabinet'
    import sim_width65 as width
    s = width.s
    from sim_split70 import plan
    assert s.TRIAL == HOME and s.OPS == SRC
    prepare = args.mode == 'check'
    for route in ((args.route,) if args.route else ROUTES):
        out = HOME/f'four91-{route}-{time.time_ns()}'
        if route in ('DE', 'DG'):
            n = 7 if route == 'DE' else 6
            harness(out, route, 'reference', n, prepare)
            if prepare:
                records = s.read(out/'controls.json')
                ref = s.read(HOME/f'score80t1{route}-reference/controls.json')
                assert records == ref and all(r['ticks'] == 50 for r in records)
                report = dict(workers=n, waves=[k*records[0]['width'] for k in plan(route,n)],
                              ticks=50, matched_reference=len(records))
        else:
            src = stage_twin(out, fast_gripper=fast)
            if prepare:
                report = check_twin(s, route)
                report['fast_gripper'] = fast
            elif route == 'TE':
                evaluation(s, out)
            else:
                twin_env(s, route)
                assert not os.environ.get('SIM_PAIR_TE')
                width.HERE = src
                width.wave(out, 'TG', 12, 'tg96')
        if prepare:
            report.update(card=s.CASES[route][0], simulator_started=False)
            s.save(out/'check.json', report)
            print(route, report, flush=True)
        else:
            print(route, out, flush=True)


if __name__ == '__main__':
    main()
