"""Read 182 midpoint (mid182 or extracted put_object_cabinet.zip). Output is for scoring only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


# All seven autonomous failures, paired with the first unused successes of the
# same training-pool stratum in the published order in hub182_cases.csv.
PAIRS = [(877, 871), (1873, 553), (1519, 1842), (1895, 964),
         (1604, 816), (1997, 1619), (1097, 1323)]


def read_case(root, seed):
    path = root / 'autonomous' / '100000' / '0' / '5' / str(seed)
    if not path.is_dir():
        path = root / 'autonomous' / str(seed)
    meta = json.loads((path / 'result.json').read_bytes())
    assert meta['seed'] == seed and meta['task'] == 'put_object_cabinet'
    assert meta['checkpoint'] == 'f083c088545ea5e4d5a345b49a983e15b9c70c68a46cf6007540c885d7714065'
    assert not meta['errors'] and not (path / 'reaction.jsonl').read_bytes().strip()
    n, calls = meta['steps'], meta['calls']
    with np.load(path / 'tape.npz', allow_pickle=False) as tape:
        u, p, w = (tape[k] for k in ('commands', 'raw', 'world'))
        count = len(calls)
        assert u.shape == (n, 14) and p.shape == (count, 160, 14)
        assert w.shape == (n + 1, 2, 3) and len(tape['states']) == n + 1
        assert tape['images'].shape == (count + 1, 3, 240, 320, 3)
        assert count == len(meta['events']) == (n + 159) // 160
        assert np.array_equal(p.reshape(-1, 14)[:n], u)
        assert hashlib.sha256(u.tobytes()).hexdigest() == meta['hashes']['commands']
        assert np.isfinite(w).all()
    assert [c['start'] for c in calls] == list(range(0, n, 160))
    assert [c['end'] for c in calls] == list(range(160, n, 160)) + [n]
    # The following privileged observations are retrospective labels only.
    obj, tray = w[:, 0].astype(float) * 1000, w[:, 1].astype(float) * 1000
    lift = obj[:, 2] - obj[0, 2]
    pull = tray[0, 1] - tray[:, 1]
    xy = np.linalg.norm(obj[:, :2] - obj[0, :2], axis=1)
    end = obj[-1, :2] - tray[-1, :2]

    def events(index):
        close = np.flatnonzero(u[:, index] < 0.5)
        if not len(close):
            return [None, None]
        first = int(close[0])
        opened = np.flatnonzero(u[first:, index] >= 0.5)
        return [first + 1, int(first + opened[0] + 1) if len(opened) else None]

    def mm(values):
        return [round(float(x), 1) for x in values]

    return dict(seed=seed, success=bool(meta['success']), steps=n, calls=count,
                grip_L=events(6), grip_R=events(13),
                lift_mm=mm([lift[160], lift.max(), lift[-1]]),
                pull_mm=mm([pull[160], pull.max(), pull[-1]]),
                drift80_mm=mm([xy[:81].max()])[0], end_xy_mm=mm(end),
                commands_sha256=meta['hashes']['commands'])


if __name__ == '__main__':
    rows = [read_case(Path(sys.argv[1]), seed) for pair in PAIRS for seed in pair]
    assert [r['success'] for r in rows] == [False, True] * len(PAIRS)
    report = dict(scoring_only=True, source='GAR 182 / 100000 / put_object_cabinet / autonomous',
                  pairs=PAIRS,
                  fields=dict(grip='1-based command steps: first below 0.5, next at least 0.5',
                              lift_mm='object z minus reset z at step 160, peak, end',
                              pull_mm='reset tray y minus current y at step 160, peak, end',
                              drift80_mm='max horizontal displacement of object through step 80',
                              end_xy_mm='object minus tray x,y at end'),
                  records=rows)
    print(json.dumps(report, indent=2, allow_nan=False))
