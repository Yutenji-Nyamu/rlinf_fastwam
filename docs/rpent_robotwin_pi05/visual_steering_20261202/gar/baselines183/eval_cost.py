"""Reread whole-wave timing and additive process costs, without importing a policy."""
import json
import statistics as st
import sys
from pathlib import Path


def analyze(root):
    timer = json.loads((root / 'timing.json').read_text())
    rows = [json.loads(p.read_text()) for p in (root/'scores').rglob('result.json')]
    assert len(rows) == 288 and len({r['seed'] for r in rows}) == 48
    assert all(r['complete'] for r in rows) and timer['failures'] == 0
    keys = ['reset_s', 'pixels_s', 'policy_s', 'preview_s', 'execution_s']
    sums = {key: round(sum(r[key] for r in rows), 2) for key in keys}
    total = sum(r['wall'] for r in rows)
    costs = {k: round(100 * v / total, 2) for k, v in sums.items()}
    return dict(episodes=len(rows), wall_s=timer['elapsed'], execution_wall_s=timer['waves'],
                per192_s=round(timer['elapsed']*192/len(rows), 2),
                extra_s=round(timer['elapsed']-timer['waves'], 2), peak_MiB=timer['peak_mib'],
                sum_process_wall_s=round(total, 2), sum_s=sums, process_pct=costs,
                pixels_median_s=round(st.median(r['pixels_s'] for r in rows), 3),
                pixels_over_20s=sum(r['pixels_s'] > 20 for r in rows), calls=sum(len(r['calls']) for r in rows))


if __name__ == '__main__':
    print(json.dumps({k: analyze(Path(sys.argv[1])/k) for k in ('24','16')}, indent=2))
