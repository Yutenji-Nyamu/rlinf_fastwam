"""Replay reviewed natural episodes and recovery-entry selections at lower effort."""
import argparse
import concurrent.futures
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

BASE = Path('/data/chenyiteng/deployment-20261202/visual-steering56')
DATA = Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
DATA_PY = '/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
CASES = [('label', 'adjust_bottle', 0), ('label', 'handover_block', 0),
         ('entry', 'click_bell', 100003), ('entry', 'beat_block_hammer', 100056)]


def read(path):
    return json.loads(path.read_text())


def events(label):
    return sorted({(e['arm'], e['kind'], e['native_frame'])
                   for stage in label['segments'] for e in stage['verified_events']})


def phases(label):
    return [{k: s[k] for k in ('start_frame', 'end_frame', 'arms', 'instruction', 'semantic_phase')}
            for s in label['segments']]


def run_case(kind, task, seed, out):
    sys.path[:0] = [str(BASE/'inference'), str(BASE/'data'), str(BASE/'rpent')]
    os.environ.update(json.loads((BASE/'inference-environment.json').read_text()))
    os.environ.pop('CODEX_SERVICE_TIER', None)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.chdir(BASE/'rpent')
    import model_budget
    old_config = model_budget.probe_config
    def lower(role, **kwargs):
        return old_config(role, **kwargs, effort='low')
    with patch.object(model_budget, 'probe_config', lower):
        if kind == 'label':
            from robotwin50_annotate import annotate
            root = DATA/'natural-success-examples-1205'
            rel = Path(task)/'episode_000000.json'
            request = root/'requests'/rel
            args = SimpleNamespace(root=out, source_cache=BASE/'robotwin-source-cache', model=None,
                data_python=DATA_PY, review_existing=False, resume_evidence=False, retry_feedback={}, timeout=240)
            result = annotate(request, args)
            candidate = read(out/'annotations'/rel)
            accepted = read(root/'annotations'/rel)
            return {'result': result, 'candidate_phases': phases(candidate), 'reviewed_phases': phases(accepted),
                    'candidate_events': events(candidate), 'reviewed_events': events(accepted),
                    'candidate_pending': candidate.get('visual_semantics_pending'), 'frames': read(request)['frame_count']}
        import select_failure_entry
        run = DATA/'natural-rollouts'/task/f'seed-{seed}'
        target = out/f'{task}-{seed}-entry.json'
        sys.argv = ['probe', '--run', str(run/'policy'), '--task-source', str(BASE/'robotwin-source-cache'/'envs'/f'{task}.py'), '--output', str(target)]
        with contextlib.redirect_stdout(io.StringIO()):
            select_failure_entry.main()
        candidate, prior = read(target), read(run/'failure-entry.json')
        keys = ('recoverable', 'prefix_steps', 'failure_mode', 'evidence', 'observed_frames')
        return {'candidate': {k: candidate.get(k) for k in keys}, 'original': {k: prior.get(k) for k in keys},
                'outcome': read(run/'done.json').get('status')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--case', type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.case is not None:
        case = CASES[args.case]
        start = time.time()
        try:
            item = run_case(*case, args.out)
        except Exception as exc:
            item = {'error_type': type(exc).__name__, 'error': str(exc)[-350:]}
        (args.out/f'case-{args.case}.json').write_text(json.dumps({'case':case,'seconds':time.time()-start,**item},indent=2))
        return
    def launch(index):
        dest = args.out/f'case-{index}.json'
        if not dest.exists():
            with (args.out/f'case-{index}.log').open('w') as log:
                subprocess.run([sys.executable, '-Bu', __file__, '--out', str(args.out), '--case', str(index)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(launch, range(len(CASES))))
    (args.out/'summary.json').write_text(json.dumps([read(args.out/f'case-{i}.json') for i in range(len(CASES))],indent=2))


if __name__ == '__main__':
    main()
