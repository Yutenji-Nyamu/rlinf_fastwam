"""Read GAR timing metadata only. No model access, prompts or individual IDs."""
import json
import statistics
import time
from pathlib import Path


def timing(root, spool, minutes=15, end=None):
    now = time.time() if end is None else end
    start = now - 60 * minutes
    groups = {}
    for line in (root / 'usage190.jsonl').read_text().splitlines():
        row = json.loads(line)
        if not start <= row['time'] <= now:
            continue
        issued, done = groups.setdefault(row['queue'], ({}, {}))
        if row['event'] == 'request':
            issued[row['request']] = row['time']
        elif row['event'] == 'receipt':
            done[row['request']] = row['time']
    result = {}
    for key, (issued, done) in groups.items():
        if key not in ('round10pi', 'pure188', 'learn188'):
            continue
        waits, elapsed = [], []
        for path in (spool / key).glob('*.query'):
            code = path.stem.rsplit('.', 1)[-1]
            if code not in issued:
                continue
            try:
                stamp = path.stat().st_mtime
            except FileNotFoundError:
                continue
            if stamp >= start:
                waits.append(max(0, issued[code] - stamp))
            if code in done:
                elapsed.append(done[code] - issued[code])
        result[key] = dict(sent=len(issued), local_samples=len(waits),
                           local_mean_s=round(statistics.mean(waits), 3) if waits else None,
                           local_max_s=round(max(waits), 3) if waits else None,
                           complete_samples=len(elapsed),
                           service_mean_s=round(statistics.mean(elapsed), 2) if elapsed else None,
                           receipts_per_min=round(len(done) / minutes, 2))
    return result


if __name__ == '__main__':
    home = Path.home() / '.local/share/gar187'
    print(timing(home, Path((home / 'project190/project.path').read_text())))
