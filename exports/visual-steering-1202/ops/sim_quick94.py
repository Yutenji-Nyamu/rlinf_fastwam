"""Opt-in paired drawer evaluation. By default inspect the reference only.

Run --confirmed only after the user selected reuse for this evaluation, when
the normal GPU pair has been assigned to this independent run. No queue hook.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import tempfile
import time

from sim_screen90 import BASE, KEYS, ROOT, join, one, proposal, q


def preview(base, phase, role, step):
    with tempfile.TemporaryDirectory(dir=ROOT, prefix='preview94-') as folder:
        plan, _ = proposal(Path(folder), base, phase, role, step)
    count = len(plan['active'])
    assert 0 < count <= 96 and count + len(plan['carry']) == 192
    return dict(reference=base, target=plan['target'], scheduler=plan['scheduler'],
                guide=plan['route'], rerun=count, reuse=len(plan['carry']),
                saved_policy_calls=plan['cached_calls'], triggers=plan['active'],
                guide_sha256=plan['target_table'], fixed=plan['fixed_tables'])


def run_confirmed(plan, base, phase, role, step):
    from sim_live79 import gpu_env
    for card in (5, 6):
        gpu_env(card)
    out = ROOT / f'quick94-{time.time_ns()}'
    out.mkdir()
    q.save(out/'plan.json', plan)
    start = time.monotonic()
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(one, out/str(i), i, base, phase, role, step) for i in (5, 6)]
        for job in jobs:
            job.result()
    for i in ('5','6'):
        fresh = q.read(out/i/'fresh.json')
        assert fresh['new'] == plan['guide_sha256'] and fresh['fixed'] == plan['fixed']
        assert fresh['active'] == {str(k):v for k,v in plan['triggers'].items()}
    join(out/'5', out/'6')
    result = q.read(out/'5/prediction.json')
    summary = dict(mode='paired', reference=base, target=plan['target'],
                   recomputed=result['fresh'], reused=result['carried'],
                   successes=result['score'], elapsed_seconds=time.monotonic()-start)
    q.save(out/'paired-result.json', summary)
    print(out/'paired-result.json', summary)


def main():
    if not __debug__:
        raise RuntimeError('Run Python with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=KEYS)
    parser.add_argument('role', choices=('final','early','best'))
    parser.add_argument('step', type=int)
    parser.add_argument('--reference', help='Completed 192-scene bank, required for prevent75')
    parser.add_argument('--confirmed', action='store_true', help='Launch the approved paired run on GPUs 5 and 6')
    args = parser.parse_args()
    base = args.reference or {'retry75':'fixed73-regrasp-46500','placement75':BASE}.get(args.phase)
    if not base or Path(base).name != base or not base.startswith(('fixed73-','cabinet-')):
        parser.error('Specify a complete same-scheduler reference, otherwise use standard evaluation')
    params = (base, args.phase, args.role, args.step)
    plan = preview(*params)
    print(json.dumps(plan, sort_keys=True), flush=True)
    if args.confirmed:
        run_confirmed(plan, *params)


if __name__ == '__main__':
    main()
