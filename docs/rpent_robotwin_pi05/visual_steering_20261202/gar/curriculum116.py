"""Compare exact label exposure under candidate GAR training mixes. No model or simulator."""
import json
from pathlib import Path
from collections import Counter
import numpy as np

from label114 import draw_mask, labels
from nested import CHANNELS

BASE = Path(__file__).resolve().parent


def read(name):
    return json.loads((BASE / name).read_bytes())


def probabilities(cap=4, free=.1, ratio=.55):
    """P(request). Apply once per sample, before clipping to available semantic labels."""
    if cap not in range(5) or not 0 <= free <= 1 or ratio <= 0:
        raise ValueError((cap, free, ratio))
    p = np.zeros(5)
    if cap == 0:
        p[0] = 1.
    else:
        p[0] = free
        weights = ratio ** np.arange(cap)
        p[1:cap+1] = (1 - free) * weights / weights.sum()
    return p


def sample(events, starts, rng, cap=4, free=.1, ratio=.55):
    """One common budget for the two arms and two jaws. A full arm target uses six values."""
    starts = np.asarray(starts)
    budget = rng.choice(5, len(starts), p=probabilities(cap, free, ratio))
    return draw_mask(events, starts, budget)


def windows():
    index = read('index112.json')['episodes']
    events = read('label114.json')['events']
    assert len(events) == len(index) == 50
    hist = np.zeros(5, dtype=int)
    values = np.zeros(5, dtype=int)
    roles = [Counter() for _ in range(5)]
    kinds = [Counter() for _ in range(5)]
    order = Counter()
    rng = np.random.default_rng(114)
    for i, (spec, item) in enumerate(zip(index, events)):
        assert spec['episode'] == item['episode'] == i
        spans = item['spans']
        marks = [(t, role, ch) for ch, entries in zip(CHANNELS, labels(spans)) for t, role in entries]
        assert len(marks) == 13 and max(t for t, _, _ in marks) <= spec['starts']
        order[tuple(name for t,name,ch in sorted(marks, key=lambda x:x[0]))] += 1
        starts = np.arange(spec['starts'])
        counts = sum(((starts < t) & (t <= starts + 50)).astype(int) for t, _, _ in marks)
        assert counts.max() <= 4
        hist += np.bincount(counts, minlength=5)
        prev = np.zeros((len(starts), 50, 14), bool)
        for k in range(5):
            mask = draw_mask(spans, starts, k)
            assert not (prev & ~mask).any()
            assert np.array_equal(mask[:, :, [0,7,6,13]].sum((1,2)), np.minimum(k, counts))
            if k == 0:
                assert not sample(spans, starts, rng, cap=0).any()
            arm = mask[:,:,[0,7]].any((1,2))
            jaw = mask[:,:,[6,13]].any((1,2))
            kinds[k].update(dict(zip(('none','arm','jaw','both'),
                                     np.bincount(arm.astype(int)+2*jaw, minlength=4).tolist())))
            for t, role, ch in marks:
                ids = starts[(starts<t) & (t<=starts+50)]
                roles[k][role] += int(mask[ids, t-1-ids, ch.start].sum())
            values[k] += mask.sum()
            prev = mask
        assert not (sample(spans, starts, rng) & ~prev).any()
    assert hist.tolist() == read('label114.json')['available']
    assert len(order)==1
    return hist, values, roles, kinds, next(iter(order))


def report():
    hist, values, roles, kinds, order = windows()
    n = int(hist.sum())

    def compare(p):
        applied = np.zeros(5)
        for j, count in enumerate(hist):
            for k, prob in enumerate(p):
                applied[min(j,k)] += count*prob
        def exposures(table):
            return {role: round(sum(w*t[role] for w,t in zip(p,table)), 2)
                    for role in sorted(table[-1])}
        return dict(request_pct=(100*p).round(3).tolist(), actual_pct=(100*applied/n).round(3).tolist(),
                    known_values_per_window=round(float(p@values/n),3),
                    by_type=exposures(kinds), by_role=exposures(roles))

    fixed = read('guide114.json')['clear_end']
    repair = {row['seed']:[e[1] for e in row['events'][1:-1]] for row in fixed if len(row['events'])>2}
    expert = read('expert_seeds116.json')
    shared = sorted(set(expert) & {row['seed'] for row in fixed})
    assert len(set(expert))==50 and len(fixed)==192 and len(shared)==34
    configs = dict(free10=probabilities(), free20=probabilities(free=.2), free30=probabilities(free=.3),
                   uniform10=probabilities(ratio=1.), progressive10=np.mean([probabilities(k) for k in range(1,5)],0))
    return dict(starts=n, counts=hist.tolist(), marks=order, repair=repair,
                expert_overlap=shared, repair_overlap=sorted(set(expert)&repair.keys()),
                expected_per_pass={key:compare(p) for key,p in configs.items()})


if __name__=='__main__':
    print(json.dumps(report(),indent=2))
