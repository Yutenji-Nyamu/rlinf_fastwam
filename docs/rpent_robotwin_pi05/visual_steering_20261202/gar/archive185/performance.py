"""Read the GAR 182 and X185 probe / timing records. No model or GPU imports."""
from pathlib import Path
from statistics import median
import json
import sys


def read(path):
    return json.loads(path.read_bytes())


def evidence(handoff, job):
    x = handoff / 'x185'
    pi = read(handoff / 'probe-32-12.json')
    last = [read(job / f'train143-{i}.json') for i in (0, 1)]
    history = [json.loads(row) for row in (handoff / 'history.jsonl').read_bytes().splitlines()]
    segments = [r for r in history if r['stage'] == 'gar182_train']
    assert [r['part'] for r in segments] == list(range(30))
    assert all(r['step'] == 200000 and len(r['step_seconds']) == 100 for r in last)
    assert all(r['cache']['mode'] == 'cache_full' for r in last)
    trial = read(x / 'probe.json')
    prepared = read(x / 'prepared.json')
    assert trial['passed'] and trial['batch'] == prepared['batch'] == 64
    assert trial['draws'] == prepared['draws'] and prepared['steps'] == 120000
    ranks = trial['ranks']
    assert len(ranks) == 2 and all(len(r['steps']) == 4 for r in ranks)
    elapsed = [max(r['steps'][i]['seconds'] for r in ranks) for i in range(4)]
    active = read(handoff / 'pi185' / 'draws64.json')
    pi_trials = [read(handoff / f'probe-64-{l}.json') for l in (12, 6)]
    assert all(not r['ok'] and r['error'] == 'out of memory' for r in pi_trials)
    result = {
        'pi182': dict(batch=32, trial_seconds=pi['median'], trial_allocated_gib=pi['allocated'],
                      b64_oom_retained_layers=[r['layers'] for r in pi_trials],
                      seconds_last_100_median_per_rank=[median(r['step_seconds']) for r in last],
                      cache_batches_last_segment=last[0]['cache']['batches'],
                      cache_hits_last_segment=last[0]['cache']['warm_batches'],
                      kv_bytes_per_window=18*2*968*256*2, segments=len(segments),
                      prefill_seconds_median_excluding_midterm=median(r['fill_s'] for r in segments if r['part'] != 15)),
        'x185': dict(batch=trial['batch'], micro=trial['micro'], accumulation=trial['accumulation'],
                     allocated_gib=[max(v['peak_GiB'] for v in r['steps']) for r in ranks],
                     seconds_slowest_rank=elapsed, seconds_last_3_median=median(elapsed[1:]),
                     prefix_bytes_per_window=200*1024*2, prefix_entries=prepared['active'],
                     prefix_gib=prepared['active']*200*1024*2/2**30),
        'pi185_draws_plan_only': {k:active[k] for k in
                                  ('batch','steps','draws','distinct','cache_slots','max_gib','draw_sha256')}}
    return result


if __name__ == '__main__':
    handoff, job, destination = map(Path, sys.argv[1:])
    destination.write_text(json.dumps(evidence(handoff, job), indent=2) + '\n')
