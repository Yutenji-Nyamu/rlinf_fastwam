"""Owner-only GAR 185 resume, after both writers have stopped.

Use recover(job, 'joint', deck) at the same boundaries as train182.training.
saved() is read-only. The staged 185 storage module owns normal rotation.
Both ranks still publish pending182-{rank}.json, one loss per B64 update.
"""
import inspect
import json
import math
from pathlib import Path
import sys

# The public tree is flat. The staged trainer keeps 182 in the five182 sibling.
_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / 'five182' if (_root / 'five182/durable182.py').is_file() else _root))
try:
    import budget182
    import durable182
finally:
    sys.path.pop(0)

JOB = 'gar185-five'
STEPS = 125_000
KEEP = (STEPS, 112_500, 100_000)


def _read(file):
    return json.loads(file.read_bytes())


def saved(job, mode='joint'):
    """Check the published full dual-rank point, ignoring an in-flight newer save."""
    job = Path(job)
    if mode != 'joint' or job.name != JOB or job.resolve() != job:
        raise ValueError('Expected the native GAR 185 five-task job')
    k = budget182.saved(job, mode)
    if not k:
        return 0
    recipe = _read(job / 'recipe.json')
    if (k > STEPS or recipe['name'] != JOB or recipe['steps'] != STEPS
            or recipe['retained'] != list(KEEP) or not recipe['parent']):
        raise ValueError('Unexpected GAR 185 training budget or recipe')
    losses = _read(job / 'checkpoint-loss-history.json')
    if not math.isfinite(losses[str(k)]):
        raise ValueError('Invalid published loss')
    # At interruption history can be one save ahead of retention118.json.
    eligible = [s for s in range(500, k + 1, 500) if s not in KEEP and str(s) in losses]
    lowest = min(eligible, key=lambda s: (losses[str(s)], s))
    expected = [STEPS, lowest, *KEEP[1:]]
    if _read(job / 'retention118.json')['evaluation'] != expected:
        raise ValueError('Unexpected GAR 185 inference selection')
    return k


def _bind():
    # Reuse the two-rank pending records, payload checks and interrupted-commit
    # protocol verbatim. Nothing is patched in the 182 modules or on disk.
    source = inspect.getsource(durable182.recover)
    for old, new in [("dict(joint='gar182-five',single='gar182-drawer')[mode]", 'JOB'),
                     ('[n,n*9//10]', 'list(KEEP)')]:
        if source.count(old) != 1:
            raise RuntimeError('Review changed durable182.recover before staging 185')
        source = source.replace(old, new)
    env = dict(vars(durable182), JOB=JOB, KEEP=KEEP, saved=saved, length=lambda mode: STEPS)
    exec(compile(source, '<durable185.recover>', 'exec'), env)
    return env['recover']


_recover = _bind()


def recover(job, mode, h):
    """Finish only the next published 500-step save using the isolated 185 deck."""
    job, h = Path(job), Path(h)
    # The unpatched 182 storage would rotate away the 100k comparison.
    if 'selected = [125000, other, 112500, 100000]' not in (h / 'storage159.py').read_text():
        raise ValueError('Expected accum.patch GAR 185 storage')
    return _recover(job, mode, h)
