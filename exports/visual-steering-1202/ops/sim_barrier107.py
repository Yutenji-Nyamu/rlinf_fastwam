"""Measure barrier and phase times from completed two-card fixed-16 evaluations.
Usage: python sim_barrier107.py EVALUATION_DIR BANK SURVEY79_DIR. Print aggregates only.
"""
from collections import Counter
from pathlib import Path
from statistics import mean, median
import json
import sys


def read(p):
    return json.loads(p.read_bytes())


def summarize(folder):
    def get(card, receipt):
        p, info = receipt
        start = int(p.stem.split('-')[1]) * 1e-9
        seeds = set(info['completed'])
        batches = [b for b in logs[card] if b['requests'][0]['seed'] in seeds]
        times = sorted((folder/f'seed-{s}/initial.json').stat().st_mtime for s in seeds)
        req = [(x['seed'], x['call']) for b in batches for x in b['requests']]
        assert all(x['numerical_width']==16 for b in batches for x in b['requests'])
        assert set(req) == {(s,c+1) for s in seeds for c in range(results[s]['calls'])}
        routed = [(x['seed'],x['call'],tuple(x['prompt_route'])) for b in batches for x in b['requests']]
        assert len(set(routed)) == len(req)
        assert not info['invalid'] and not info['stalled'] and info['code']==0
        assert start<=times[0]<=times[-1]<=start+info['seconds']
        first = batches[0]['time'] - batches[0]['seconds'] - start
        last = batches[-1]['time'] - start
        assert 0 < first < last < info['seconds']
        return dict(start=start,wall=info['seconds'],until_first=first,
                    policy_span=last-first,drain=info['seconds']-last,
                    first_four=times[min(3,len(times)-1)]-start,
                    last_init=times[-1]-start,requests=len(req),batches=len(batches),
                    policy=sum(b['seconds'] for b in batches),
                    steps=sum(results[s]['steps'] for s in seeds),count=len(seeds))

    summary = read(folder/'summary.json')
    results = {v['seed']:v for v in map(read,folder.glob('seed-*/result.json'))}
    assert len(results)==summary['n']==192
    assert sum(x['native_success'] for x in results.values())==summary['success']
    logs = {}
    waves = {}
    for card in [5,6]:
        logs[card]=list(map(json.loads,(folder/f'batches-g{card}.jsonl').read_bytes().splitlines()))
        waves[card] = [get(card,(p,read(p))) for p in sorted(folder.glob(f'wave-*-g{card}.json'))]
        assert sum(w['batches'] for w in waves[card])==len(logs[card])
    pairs = list(zip(waves[5],waves[6],strict=True))
    assert sum(x['count']+y['count'] for x,y in pairs)==192
    assert all(abs(x['start']-y['start'])<1 for x,y in pairs)
    slow = [max(pair,key=lambda w:w['wall']) for pair in pairs]
    full = sum(w['wall'] for w in slow)
    independent = max(sum(w['wall'] for w in side) for side in waves.values())
    fields = ('until_first','policy_span','policy','drain')
    s = {f:sum(w[f] for w in slow[:2]) for f in fields}
    s.update(run=summary['label'].split('-cabinet-train')[0].removeprefix('cabinet-'),
             synchronized=full, independent=independent,saved=full-independent,
             extra=full-sum(w['wall'] for w in slow[:2]),steps=sum(x['steps'] for x in results.values()),
             requests=sum(w['requests'] for side in waves.values() for w in side),success=summary['success'],
             full_batches=sum(a['batches']+b['batches'] for a,b in pairs[:2]),
             wave_cards_s=[[round(x['wall'],3),round(y['wall'],3)] for x,y in pairs],
             wave_one_initial_finish_s=[round(w['last_init'],3) for w in pairs[0]],
             wave_one_first_four_s=[round(w['first_four'],3) for w in pairs[0]])
    return {k:round(v,3) if isinstance(v,float) else v for k,v in s.items()}


def match_cost(files, bank, scenes):
    seeds = read(bank)['seeds']
    keys = {s:read(scenes/str(s)/'events.json')['digest'] for s in seeds}
    assert len(keys)==192

    def matching(lanes):
        bags = [[keys[s] for s in seeds[i::lanes]] for i in range(lanes)]
        mid = 96//lanes
        return sum(sum((Counter(b[:mid])&Counter(b[mid:])).values()) for b in bags)

    # Use only complete first waves. Compare previous-scene-to-current-scene
    # gaps across lanes at the same within-worker rank in the same trial.
    diffs = []
    for meta in files:
        folder = meta.parent
        lanes = [read(p)['seeds'] for p in folder.glob('cpu-planner-*.json')]
        lanes = [lane for lane in lanes if lane[0] in seeds[:96]]
        assert sorted(lanes)==sorted([seeds[i:96:8] for i in range(8)])
        for index in range(1,12):
            repeated, fresh = [], []
            for lane in lanes:
                s,t = lane[index-1:index+1]
                dt = ((folder/f'seed-{t}/initial.json').stat().st_mtime -
                      (folder/f'seed-{s}/initial.json').stat().st_mtime)
                assert dt > 0
                items = repeated if keys[t] in {keys[z] for z in lane[:index]} else fresh
                items.append(dt)
            if repeated and fresh:
                diffs.append((len(repeated),mean(repeated),mean(fresh)))

    n=sum(k for k,_,_ in diffs)
    return dict(lane_match=matching(8),card_match=matching(2),paired_ranks=len(diffs),repeat_starts=n,
                repeat_s=round(sum(k*x for k,x,y in diffs)/n,3),
                fresh_s=round(sum(k*y for k,x,y in diffs)/n,3),
                median_delta_s=round(median(x-y for k,x,y in diffs),3),
                faster_ranks=sum(x<y for k,x,y in diffs))


def main(root,bank,scenes):
    # Freeze the cohort. Later completed jobs should not move the comparison.
    labels = [
        "placement75-best-24000",
        "placement75-best-32500",
        "placement75-early-22500",
        "placement75-early-36000",
        "placement75-final-25000",
        "placement75-final-40000",
        "placement75-route-only-44500",
        "prevent75-best-34500",
        "prevent75-early-36000",
        "prevent75-final-40000",
        "retry75-best-23500",
        "retry75-best-38000",
        "retry75-early-22500",
        "retry75-final-25000",
        "retry75-final-40000"
    ]
    files = [root/f'cabinet-{label}-cabinet-train-origin192-v1/formal/A/summary.json' for label in labels]
    rows = [summarize(d.parent) for d in files]
    measures = ('synchronized','independent','saved','extra','until_first','policy_span','policy','drain','steps','requests','full_batches')
    stats = {k:round(sum(r[k] for r in rows),3) for k in measures}
    stats['saved_pct']=round(100*stats['saved']/stats['synchronized'],3)
    print(json.dumps(dict(total=stats,asset_gaps=match_cost(files,bank,scenes),rows=rows),indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
