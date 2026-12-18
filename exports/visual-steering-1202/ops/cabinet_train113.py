"""Isolated joint drawer ablation. Use the existing 75 trainer, 73 service and 112 router."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from omegaconf import OmegaConf
from cabinet_iteration75 import BANK, cs, panel, q, read, save

ROOT = cs.ROOT / 'iteration113'
REF = 'cabinet-joint93-mix108b-36000-40000-34500'
ORIGIN = cs.FAST / 'slot2-prevent75-256-adamw'
STEPS = {'prevent113': 25000, 'reopen113': 30000}
OPS = q.OPS


def original():
    spec = read(cs.FAST / REF / 'size_slots.json')
    assert spec['scheduler'] == 'cabinet-joint93'
    assert {k: Path(v['checkpoint']).name for k, v in spec['tables'].items()} == {
        'task': 'global_step_50000', 'prevent': 'global_step_34500',
        'regrasp': 'global_step_40000', 'recenter': 'global_step_36000'}
    return spec


def configure(phase, parent, pools):
    job = cs.FAST / f'slot2-{phase}-256-adamw'
    src = max((ORIGIN / 'launches').glob('*/size_ranking.yaml'))
    cfg = OmegaConf.load(src)
    task = original()['tables']
    assert str(parent / 'size_prompt.pt') == cfg.actor.frozen_prompt
    assert str(parent) == task['task']['checkpoint']
    init = str(Path(task['prevent']['checkpoint']) / 'size_prompt.pt') if phase == 'prevent113' else True
    cfg.runner.logger.experiment_name = job.name
    cfg.runner.resume_dir = None
    cfg.runner.max_steps = cfg.actor.optim.total_training_steps = STEPS[phase]
    cfg.actor.size_initial_guide_from_task = init
    cfg.data.size_manifest = str(job / 'windows.json')
    a = cfg.actor
    assert Path(cfg.runner.logger.log_path) == job.parent and cfg.runner.save_interval == 500
    assert a.micro_batch_size == 16 and a.global_batch_size == 32 and a.prompt_length == 256
    assert a.size_shared_vision and a.size_vision_cache_gib == 144 and len(a.size_retained_layers) == 6
    assert a.size_slot2_attention_mode == 'fuse-score+cast+norm+ordered+fork+dual/fwd,gpu12'
    assert cfg.data.size_phase_clip and not cfg.data.size_guided and cfg.data.size_task == 'put_object_cabinet'
    recipe = read(ORIGIN / 'recipe.json')
    assert recipe['draw'] == dict(raw=1, critical=2, recovery=3)
    assert set(pools) == set(recipe['draw'])
    assert len(pools['raw']) == len(pools['critical']) == 50 and pools['recovery']
    frames = {k: sum(j-i for r in rows for i, j in r['spans']) for k, rows in pools.items()}
    recipe.update(phase=phase, source=str(src), steps=STEPS[phase], decay=STEPS[phase], frames=frames)
    recipe['performance']['size_initial_guide_from_task'] = init
    return job, cfg, recipe


def make_cfg(slot, phase, parent):
    assert slot == 2
    pools = read(ROOT / phase / 'manifest.json')
    job, cfg, recipe = configure(phase, parent, pools)
    job.mkdir(parents=True, exist_ok=True)
    for name, values in [('windows.json', pools), ('recipe.json', recipe)]:
        path = job / name
        if path.exists():
            if read(path) != values:
                raise ValueError(f'Changed training input {path}')
        else:
            save(path, values)
    return job, cfg


def stage(dst):
    """Private worker entry points. All subprocesses use their normal venv and physical GPU scope."""
    runtime = (OPS / 'size_runtime.py').read_text()
    episode = (q.B / 'inference/size_eval_episode.py').read_text()
    replace = [
        # Keep the solver and screened-reset receipts rooted at the validated deployment.
        ('Path(__file__).resolve().parents[1]', f'Path({str(q.B)!r})', 2),
        ('"cabinet-joint93"', '"cabinet-joint113"', 4),
        ('from cabinet_route75 import Drawer75', 'from cabinet_route112 import Drawer112', 1),
        ('self.oracle_slots=Drawer75(self.task,seed,self.slot_scheduler.split("-")[1][:-2])',
         "self.oracle_slots=Drawer112(self.task,seed,'joint')\n"
         "                self.oracle_slots.retried='reopen' not in json.loads(slot_bank.read_bytes())['tables']", 1),
        ('if self.oracle_slots.plan(self.step,points(self.task),before,actions):',
         'if self.oracle_slots.brake is not None:\n'
         '                    actions=actions.copy()\n'
         '                    np.save(self.out/f"pre-retreat-{self.step:04d}.npy",actions)\n'
         '                if self.oracle_slots.plan(self.step,points(self.task),before,actions):', 1),
        ('log["checks"]=self.oracle_slots.checks', 'log["checks"]=self.oracle_slots.checks\n'
         '            if hasattr(self.oracle_slots,"spans"):log["spans"]=self.oracle_slots.spans', 1)]
    for old, new, n in replace:
        if episode.count(old) != n:
            raise ValueError('Check upstream episode source: ' + old)
        episode = episode.replace(old, new)
    target = 'str(B/"inference/size_eval_episode.py")'
    assert runtime.count(target) == 1
    runtime = runtime.replace(target, repr(str(dst / 'episode113.py')))
    for name, text in [('size_runtime.py', runtime), ('episode113.py', episode)]:
        source = f'import sys\nsys.path.append({str(OPS)!r})\n' + text
        compile(source, str(dst / name), 'exec')
        (dst / name).write_text(source)


@contextmanager
def workers():
    with TemporaryDirectory(prefix='drawer113-') as tmp:
        stage(Path(tmp))
        with patch.object(q, 'OPS', Path(tmp)), patch.object(q, 'start_service', panel.launch):
            yield


def audit(folder, scheduler):
    cohort = read(BANK)
    batch = set()
    for f in folder.glob('batches-g*.jsonl'):
        for line in f.read_bytes().splitlines():
            for r in json.loads(line)['requests']:
                assert r['numerical_width'] == 16
                batch.add((r['seed'], r['noise_seed'], tuple(r['prompt_route'])))
    wins, retreats = [], []
    routes = {k: [] for k in ('prevent', 'regrasp', 'recenter', 'reopen')}
    for seed in cohort['seeds']:
        case = folder / f'seed-{seed}'
        if read(case / 'result.json')['native_success']:
            wins.append(seed)
        events = read(case / 'slot-events.json')
        assert events['scheduler'] == scheduler
        brakes = {e['step'] for e in events['events'] if e.get('retreat') == 16}
        if brakes:
            retreats.append(seed)
        for j, chunk in enumerate(map(json.loads, (case / 'chunks.jsonl').read_bytes().splitlines()), 1):
            noise = int.from_bytes(hashlib.sha256(f'put_object_cabinet:{seed}:{j}'.encode()).digest()[:8], 'big') % (2**63-1)
            assert noise == chunk['noise_seed'] and chunk['instruction'] == cohort['by_seed'][str(seed)]['text']
            assert (seed, noise, tuple(chunk['route'])) in batch
            if chunk['start'] in brakes:
                assert chunk['end'] - chunk['start'] <= 16
                continue  # Commanded retreat is deterministic, not the predicted action.
            for key in routes:
                if key in chunk['route'] and seed not in routes[key]:
                    routes[key].append(seed)
    assert len(cohort['seeds']) == 192
    return dict(success=len(wins), failed=sorted(set(cohort['seeds']) - set(wins)),
                retreats=sorted(retreats), routes=routes)


def evaluate(phase, role, prevent, reopen=None):
    spec = original()
    spec['scheduler'] = 'cabinet-joint113'
    spec['tables']['prevent']['checkpoint'] = str(prevent)
    tag = f'cabinet-joint113-{phase}-{role}-{prevent.name[12:]}'
    if reopen is not None:
        spec['tables']['reopen'] = dict(table='guide', checkpoint=str(reopen))
        tag += '-' + reopen.name[12:]
    wt = cs.FAST / tag
    if (wt / 'size_slots.json').exists():
        assert read(wt / 'size_slots.json') == spec
    save(wt / 'size_slots.json', spec)
    label = tag + q.CABINET_PROTOCOL
    with workers():
        stats = q.evaluate(label, wt, 'A', 'formal')
    assert stats['n'] == 192 and stats['language_protocol'] == read(BANK)['sha256']
    report = audit(q.EVALUATION / label / 'formal/A', spec['scheduler'])
    assert report['success'] == stats['success']
    assert reopen is not None or not report['routes']['reopen']
    report.update(tag=tag, role=role, prevent=str(prevent), reopen=str(reopen) if reopen else None)
    save(ROOT / phase / f'{role}.json', report)
    print(tag, report['success'], flush=True)
    return report


def train(phase):
    ref = read(ROOT / ('baseline/old.json' if phase == 'prevent113' else 'selected-prevent.json'))
    parent = Path(original()['tables']['task']['checkpoint'])
    with patch.object(cs, 'make_cfg', make_cfg), patch.dict(cs.STEPS, {2: STEPS[phase]}):
        weights = cs.train(2, phase, parent)
    reports = [ref]
    for role in cs.ORDER:
        path = weights[role]
        reports.append(evaluate(phase, role, path) if phase == 'prevent113' else
                       evaluate(phase, role, Path(ref['prevent']), path))
    best = max(reports, key=lambda r: r['success'])
    save(ROOT / phase / 'scores.json', {r['tag']: r['success'] for r in reports})
    save(ROOT / ('selected-prevent.json' if phase == 'prevent113' else 'selected-joint.json'), best)


def check():
    from size_pools import PoolWindows
    assert tuple(q.CARDS) == (5, 6) and panel.WIDTH == 16
    with workers():
        assert q.start_service == panel.launch
    assert q.OPS == OPS
    for phase in STEPS:
        f = ROOT / phase / 'manifest.json'
        pools = read(f if f.exists() else ORIGIN / 'windows.json')
        _, cfg, recipe = configure(phase, Path(original()['tables']['task']['checkpoint']), pools)
        dataset = PoolWindows(pools, {}, 1000, 500, 503)
        draw = Counter(dataset.locate(i)[0] for i in range(len(dataset)))
        assert draw == dict(raw=16, critical=32, recovery=48)
        print(phase, 'actual' if f.exists() else 'old-pool fixture', recipe['frames'], draw,
              cfg.actor.size_initial_guide_from_task, cfg.runner.max_steps)
    result = audit(q.EVALUATION / (REF + q.CABINET_PROTOCOL) / 'formal/A', 'cabinet-joint93')
    print('original', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('check', 'baseline', 'prevent', 'reopen', 'run'))
    mode = parser.parse_args().mode
    if mode == 'check':
        check()
    if mode in ('baseline', 'run'):
        evaluate('baseline', 'old', Path(original()['tables']['prevent']['checkpoint']))
    if mode in ('prevent', 'run'):
        train('prevent113')
    if mode in ('reopen', 'run'):
        train('reopen113')
