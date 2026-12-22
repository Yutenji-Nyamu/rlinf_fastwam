"""Reproduce GAR 143 metrics. Arguments: selection folder, training job folder, mix143.json."""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(path.read_bytes())

def report(sel, dest, mix):

    def series(folder):
        return [json.loads(l) for l in (folder / 'reaction.jsonl').read_bytes().splitlines()]

    def win(s):
        return sel / 'rollouts' / s['label'] / 'formal/A'

    def med(a):
        return round(statistics.median(a), 4) if a else None
    data = read(mix)['all']
    old = {int(r['scene'].split('-')[-1]) for r in data[50:89]}
    new = {int(r['scene'].split('_')[-1]) for r in data[89:]}
    roles = read(sel / 'candidates-all.json')
    paired = read(sel / 'paired.json')
    media = read(sel / 'media.json')['groups']
    vals = []
    summ = []
    specific = {}
    seen = set()
    for spec, p, m in zip(roles, paired, media, strict=True):
        assert spec['label'] == p['label'] == m['label']
        s = read(sel / (spec['label'] + '.json'))
        mode = s['mode']
        step = s['step']
        f = win(spec)
        failed = set(s['failed'])
        assert s['n'] == 192 and s['success'] == p['success'] == m['success'] == 192 - len(failed)
        if mode == 'guided-k0':
            base = failed
            seen = set((int(x.name[5:]) for x in f.glob('seed-*')))
            assert len(seen) == 192
        assert set(p['rescued']) == base - failed and set(p['lost']) == failed - base
        res = {k: s[k] for k in ('step', 'mode', 'success', 'failed', 'calls', 'actual_counts')}
        res.update({k: p[k] for k in ('rescued', 'lost', 'net')})
        res.update(video_bytes=m['video_bytes'], actions=m['actions'])
        if mode == 'reactive':
            flags = Counter()
            events = {}
            review = Counter()
            per = Counter()
            for seed in sorted(seen):
                case = f / f'seed-{seed}'
                u = read(case / 'result.json')
                assert u['native_success'] == (seed not in failed)
                a = series(case)
                op = []
                for y in a:
                    d = y['decision']
                    if d['route'] == 'review':
                        review[seed] += 1
                        continue
                    if y['outcome'] not in ['regenerated', 'reobserved']:
                        continue
                    assert d['goals']
                    op.append([y['start'], d['route'], d['reason'], len(d['goals'])])
                if op:
                    flags['changed'] += 1
                    flags['goals'] += len(op)
                    per[op[0][1]] += 1
                if seed in failed | base or op:
                    events[seed] = dict(steps=u['steps'], ok=u['native_success'], guided=op, reviews=review[seed])
            report = s['reaction']
            assert flags['goals'] == sum(s['actual_counts'][1:])
            assert sum(review.values()) == sum(p['review'].values())
            res.update(touched=flags['changed'], guided_windows=flags['goals'], by_first_route=dict(per), review_events=sum(review.values()), review_seeds=sum((n > 0 for n in review.values())), fallback=p['review'], outcomes=report['outcomes'], preview_median_s=p['cpu_preview_s']['median'])
            specific[step] = events
        vals.append(res)
    for n in (50000, 48000, 45000):
        r = read(sel / f'runtime-{n}/verified.json')
        rows = [c for group in r['reports'] for c in group['cases']]
        summ.append(dict(step=n, load_s=r['load_s'], total_s=r['total_s'], fresh=sum((not v['reuse'] for v in rows)), reused=sum((v['reuse'] for v in rows)), build_fresh_s=med([v['build'] for v in rows if not v['reuse']]), build_reused_s=med([v['build'] for v in rows if v['reuse']]), run_s={group['budget']: med([v['run'] for v in group['cases']]) for group in r['reports']}))
    hist = read(dest / 'checkpoint-loss-history.json')
    stats = [read(dest / f'train143-{rank}.json') for rank in range(2)]
    out = dict(matrix=vals, training={'loss500': {s: hist[str(s)] for s in [500, 1000, 5000, 10000, 20000, 30000, 40000, 45000, 48000, 50000]}, 'new_draws': sum((v['added'] for v in stats)), 'raw': sum((v['raw'] for v in stats)), 'steps': stats[0]['step'], 'entries': min((v['cache']['entries'] for v in stats)), 'conflicts': sum((v['cache']['conflicts'] for v in stats)), 'last_compute_s': [med(v['step_seconds']) for v in stats]}, overview=read(sel / 'overall.json'), details=specific, old_recovery=sorted(old & seen), new_recovery=sorted(new & seen), runtime=summ)
    result = out
    out = []
    for r in read(sel / 'additional.json')['reactive']:
        step = r['step']
        root = win(next((x for x in roles if x['step'] == step and '-reactive-' in x['label'])))
        selfmode = next((x for x in read(sel / 'candidates-all.json') if x['step'] == step and x['budget'] == 0))
        base = sel / 'rollouts' / selfmode['label'] / 'formal/A'
        matched = 0
        diff = []
        examples = {}
        late = []
        active = []
        for case in sorted(root.glob('seed-*')):
            seed = int(case.name[5:])
            ref = base / case.name
            acts = [json.loads(l) for l in (case / 'reaction.jsonl').read_text().splitlines()]
            rx = read(case / 'result.json')
            ry = read(ref / 'result.json')
            choice = [x['start'] for x in acts if x['outcome'] in ('reobserved', 'regenerated')]
            if rx['steps'] > 400 and rx['native_success']:
                late.append((seed, rx['steps']))
            if choice:
                active.append(seed)
            with np.load(ref / 'executed142.npz', allow_pickle=False) as x, np.load(case / 'executed142.npz', allow_pickle=False) as y:
                a, b = (x['issued14'], y['issued14'])
                n = min(len(a), len(b))
                d = np.nonzero(np.any(a[:n] != b[:n], 1))[0]
                first = int(d[0]) if len(d) else n
                if not choice and first == n and (len(a) == len(b)):
                    matched += 1
                if first < (choice[0] if choice else n) or (not choice and len(a) != len(b)):
                    diff.append((seed, first, choice[:1]))
                if step == 48000 and (not rx['native_success'] or not ry['native_success']):

                    def val(z, t):
                        goal = z['drawer_xyz'][t, :2]
                        e = z['object_xyz'][t, :2] - goal
                        return [round(float(i), 4) for i in [z['issued14'][t, 6], z['grip'][t, 0], np.linalg.norm(e) * 1000, np.linalg.norm(z['object_xyz'][t, :2] - z['left_tcp_xyz'][t, :2]) * 1000, 1000 * (z['object_xyz'][t, 2] - z['object_xyz'][0, 2])]]
                    info = dict(common=first, steps=[len(a), len(b)], end=[val(x, -1), val(y, -1)], times={})
                    for t in sorted(set([100, 200, 242, 250, first + 1])):
                        if t <= n:
                            info['times'][t] = [val(x, t - 1), val(y, t - 1)]
                    examples[seed] = info
        out.append(dict(step=step, unmodified=matched, active=active, drift=diff, late=late, examples=examples))
    result['paired_audit'] = out
    assert len(vals) == 19 and sum((v['unmodified'] + len(v['active']) for v in out)) == 576
    assert all((not v['drift'] for v in out))
    return result
if __name__ == '__main__':
    print(json.dumps(report(*(Path(arg) for arg in sys.argv[1:])), ensure_ascii=False))
