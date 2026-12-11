"""Summarize a real fused slot-2 update and steady-state production step times."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import statistics

import yaml
from size_sort_training_trace import analyze


def active_ms(intervals):
    total = 0
    end = float('-inf')
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return round(total / 1000, 2)


def phase_summary(path):
    with gzip.open(path, 'rt') as stream:
        events = json.load(stream)['traceEvents']
    cpu = [e for e in events if e.get('cat') in ('cpu_op', 'user_annotation') and 'dur' in e]
    backward = [e for e in cpu if e['name'].startswith('autograd::engine::evaluate_function')]
    start = min(e['ts'] for e in backward)
    end = max(e['ts'] + e['dur'] for e in backward)
    launched = {e['args']['External id']: e['ts'] for e in cpu if 'External id' in e.get('args', {})}
    operators = {e['args']['External id']: e['name'] for e in cpu if 'External id' in e.get('args', {})}
    kernels = [e for e in events if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and e.get('ph') == 'X']
    gpu_intervals = defaultdict(list)
    counts = Counter()
    forward = Counter()
    for e in kernels:
        at = launched.get(e.get('args', {}).get('External id'))
        phase = 'unattributed' if at is None else 'before_backward' if at < start else 'backward' if at <= end else 'after_backward'
        gpu_intervals[phase].append((e['ts'], e['ts'] + e['dur']))
        if '_scale_mask' in e['name']:
            counts[phase] += 1
        if phase == 'before_backward':
            owner = operators.get(e.get('args', {}).get('External id'), 'unattributed')
            forward[owner] += e['dur']
    return dict(device_busy_ms={k: active_ms(v) for k, v in gpu_intervals.items()},
                scale_mask_launches=dict(counts), forward_ops_ms=[
                    [name, round(us / 1000, 2)] for name, us in forward.most_common(12)],
                all_device_busy_ms=active_ms(sum(gpu_intervals.values(), [])))


def recent_steps(job):
    # Compare the same B32/6-layer layout. Drop startup and include regular saves.
    rows = []
    for log in sorted(job.glob('launches/*/driver.log')):
        cfg = yaml.safe_load((log.parent/'size_ranking.yaml').read_text())
        a = cfg['actor']
        if a['micro_batch_size'] != 16 or len(a.get('size_retained_layers', ())) != 6:
            continue
        values = {}
        data = log.read_bytes().decode(errors='replace')
        for step, seconds, train in re.findall(r'(\d+)/\d+ \[[^\r\n]*?time/step=([\d.]+)[^\r\n]*?time/training=([\d.]+)', data):
            values[int(step)] = (float(seconds), float(train))
        if len(values) < 100:
            continue
        steps = sorted(values)[30:]
        steps = steps[-1500:]
        elapsed = sorted(values[i][0] for i in steps)
        rows.append(dict(first=steps[0], last=steps[-1], n=len(steps), attention=a.get('size_slot2_attention_mode','native'),
                         mean_s=round(statistics.mean(elapsed),4), median_s=statistics.median(elapsed),
                         training_mean_s=round(statistics.mean(values[i][1] for i in steps),4)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--trace-dir',type=Path,required=True)
    parser.add_argument('--step',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    ranks=[]
    for rank in (0,1):
        path=args.trace_dir/f'step-{args.step}-rank-{rank}.json.gz'
        ranks.append({'rank':rank,**phase_summary(path),**analyze(path)})
    report=dict(step=args.step,production_runs=recent_steps(args.job),ranks=ranks)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    for row in ranks:
        print(row['rank'], row['device_busy_ms'], row['scale_mask_launches'], row['kernels_summed_ms'], row['operators_ms'][:16])
    print('production', report['production_runs'][-4:])


if __name__ == '__main__':
    main()
