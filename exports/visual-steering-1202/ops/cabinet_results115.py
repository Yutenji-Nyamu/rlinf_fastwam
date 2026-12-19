"""Summarize official drawer recovery results and TensorBoard scalars, read only."""
import json
from pathlib import Path
import sys
from statistics import mean, median
import time
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS


def read(p):
    return json.loads(p.read_bytes())


def progress(folder):
    losses = {}
    for launch in folder.glob('launches/*/driver-identity.json'):
        pid = read(launch)['pid']
        for path in (folder.parent / 'tensorboard').glob(f'events.out.tfevents.*.{pid}.*'):
            tb = EventAccumulator(str(path), size_guidance={SCALARS:0}).Reload()
            if 'train/loss' in tb.Tags()['scalars']:
                losses.update((e.step + 1, (e.wall_time, e.value)) for e in tb.Scalars('train/loss'))
    top = max(losses)
    assert len(losses) == top
    times, vals = zip(*(losses[s] for s in range(1, top+1)))
    def avg(a):
        return round(mean(a), 8)
    def series(n):
        return [[i, avg(vals[i-n:i])] for i in range(n, top+1, n)]
    saved = sorted(read(p)['step'] for p in folder.glob('checkpoints/global_step_*/size_complete.json')
                   if (p.parent/'size_prompt.pt').is_file())
    return dict(step=top, last_saved=saved[-1], recent_s=round(median(np.diff(times[-301:])),3),
                avg_500=avg(vals[-500:]), first_500=avg(vals[:500]), series50=series(50),
                saved_loss=[[s, avg(vals[s-500:s])] for s in saved if 500 <= s <= top])


def compare(ev, tag, seeds):
    base = ev / (tag+'-cabinet-train-origin192-v1') / 'formal/A'
    wins, details, touched = [], {}, []
    widths = {r['numerical_width'] for f in base.glob('batches-g*.jsonl')
              for line in f.read_text().splitlines() for r in json.loads(line)['requests']}
    assert widths == {16}
    for seed in seeds:
        folder = base / f'seed-{seed}'
        result = read(folder/'result.json')
        assert result['seed'] == seed and not result['interventions']
        if result['native_success']:
            wins.append(seed)
        events = read(folder/'slot-events.json')['events']
        if any(r['kind']=='prevent' for r in events):
            touched.append(seed)
        if seed not in (70,819,877,892,964):
            continue
        with np.load(folder/'scorer.npz') as x:
            a = x['step_xyz_tcp_grip_qpos']
        assert len(a) == result['steps']
        obj = a[:,1:4]
        handoff = next((e['step'] for e in events if e['kind']=='lifted'), None)
        key = dict(ok=result['native_success'], steps=len(a), events=[[e['step'],e['kind']] for e in events],
                   drawer_travel_mm=round(float(np.ptp(a[:,5]))*1000,1))
        if handoff:
            j = handoff - 1
            k = j+int(np.argmax(np.linalg.norm(np.diff(obj[j:],axis=0),axis=1)))+1
            key.update(peak_step=k+1, jump_mm=round(1000*float(np.linalg.norm(obj[k]-obj[k-1])),1),
                       left_open=round(float(a[k,13]),3), diff_mm=(np.round((obj[k]-obj[k-1])*1000,1)).tolist())
        details[seed] = key
    return dict(count=len(seeds),width=16,success=len(wins),failed=sorted(set(seeds)-set(wins)),
                prevent=touched, cases=details)


if __name__ == '__main__':
    jobs, ev, bank = map(Path,sys.argv[1:4])
    seeds = read(bank)['seeds']
    assert len(set(seeds)) == len(seeds) == 192
    training = {k:progress(jobs/f'slot2-{k}113-256-adamw') for k in ('prevent','reopen')}
    runs = {'previous':'cabinet-joint93-mix108b-36000-40000-34500',
            'new_router':'cabinet-joint113-baseline-old-34500',
            '22500':'cabinet-joint113-prevent113-early-22500',
            '24500':'cabinet-joint113-prevent113-best-24500',
            '25000':'cabinet-joint113-prevent113-final-25000'}
    results = {k:compare(ev,tag,seeds) for k,tag in runs.items()}
    print(json.dumps(dict(at=time.strftime('%Y-%m-%d %H:%M:%S'),training=training,runs=results),allow_nan=False))
