"""Paired native X and pi failure audit. Reads rollout arrays only. No simulator, GPU or writes."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

TASKS = ['put_object_cabinet', 'handover_block', 'place_can_basket',
         'place_cans_plasticbox', 'scan_object']


def read(path):
    return json.loads(path.read_bytes())


def first(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


def diagnose(t, w, st):
    """Each flag uses only the prefix ending at its recorded step. Stage uses the full tape."""
    z = w[:, :, 2] - w[0, :, 2]
    peak = z.max(0)
    hits = {}
    closes = [first(st[:, k] < .5) for k in (6, 13)]
    a = dict(peak_mm=[round(float(z0)*1000, 1) for z0 in peak], close=closes, flags=hits)

    # The first can / object1 is on the side given by its initial x-coordinate.
    if t in (2, 3):
        side = int(w[0, 0, 0] > 0)
        i = closes[side]
        if i is not None:
            k = 26+side*7
            tcp = st[:, k:k+3]
            dist = np.linalg.norm(tcp-w[:, 0], axis=1)
            if i+40 < len(st):
                a.update(side=side, xy_drift_mm=round(float(np.linalg.norm(
                    w[i, 0, :2]-w[0, 0, :2]))*1000, 1),
                    tcp_up_mm=round(float(tcp[i+40, 2]-tcp[i, 2])*1000, 1),
                    object_up_mm=round(float(z[i+40, 0])*1000, 1),
                    gap40_mm=round(float(dist[i+40])*1000, 1))
            # Trigger on the first separation during the initial 40-step lift.
            lost = first((dist[i:i+41] > .12) & (st[i:i+41, 6+side*7] < .5))
            if lost is not None:
                hits['lost_can'] = i + lost
                is_closed = st[:, 6+side*7] < .5
                # Keep a recoverable example if the same hand opens and regrips.
                reclose = np.flatnonzero(is_closed[1:] & ~is_closed[:-1]) + 1
                a['reclose'] = [int(j) for j in reclose if j > i+lost]
                a['next_lift80'] = first((np.arange(len(z)) > i+lost) & (z[:, 0] > .08))
    if t == 0:
        # Do not infer an obstruction from a single large command. Require sustained lag.
        lag = np.linalg.norm(st[:, :6] - st[:, 14:20], axis=1)
        if len(lag) >= 10:
            late = first(np.convolve((lag > .2).astype(int), np.ones(10), mode='valid') == 10)
            if late is not None:
                hits['left_tracking_lag'] = late + 9
        i = closes[0]
        # Negative control. Drawer lifting is deliberately delayed while the other hand opens it.
        if i is not None and i+40 < len(st) and max(z[i:i+41, 0]) < .033:
            hits['reject_early_test'] = i+40
        high = first(z[:, 0] > .15)
        if high is not None and high+240 < len(st):
            j = high+240
            if z[j, 0] > .15 and np.all(st[j-119:j+1, 6] < .5):
                hits['stuck_high'] = j
        a['end_mm'] = round(float(z[-1, 0])*1000, 1)
        stage = ('no_lift' if peak[0] < .033 else 'below_table' if z[-1, 0] < -.1 else
                 'high_closed' if z[-1, 0] > .15 and st[-1, 6] < .5 else 'carry_or_release')
    elif t == 1:
        # Same definitions as recovery185/signals.py
        i = closes[0]
        end = i if i is not None else min(100, len(st)-1)
        pushed = first(np.linalg.norm(w[:end+1, 0, :2]-w[0, 0, :2], axis=1) > .020)
        if pushed is not None:
            hits['pushed_before_grip'] = pushed
        if i is not None and i+40 < len(st) and max(z[i:i+41, 0]) < .033:
            hits['empty_after_grip'] = i+40
        stage = ('no_lift' if peak[0] < .033 else 'before_center' if w[:, 0, 0].max() < 0
                 else 'handover_or_place')
    elif t == 2:
        delta = np.abs(w[:, 0]-w[:, 1]).sum(1)
        for key, j in [('outside_at_handle', closes[1-side]), ('outside_at_lift', first(z[:, 1] > .02))]:
            if j is not None and delta[j] >= .15:
                hits[key] = j
        stage = ('low_can' if peak[0] < .1 else 'not_near_basket' if not np.any(
            (delta < .15) & (z[:, 0] > 0)) else 'basket_low' if peak[1] < .033 else 'lift_or_hold')
    elif t == 3:
        j = first(z[:, 2] > .05)
        if j is not None:
            hits['box_up'] = j
        stage = ('first_low' if peak[0] < .05 else 'second_low' if peak[1] < .05
                 else 'box_up' if j is not None else 'transport_or_release')
    elif t == 4:
        i = first((st[:, 6] < .5) & (st[:, 13] < .5))
        if i is not None and i+40 < len(st) and np.any(z[i+40, :2] < .033):
            hits['one_low'] = i+40
        stage = ('scanner_low' if peak[0] < .033 else 'object_low' if peak[1] < .033
                 else 'lost_object' if min(z[-1, :2]) < .033 else 'alignment_or_hold')
    return a, stage


def drawer_tracking(path, st, hashes):
    """Official RT2 EE [xyz,wxyz,g] -> actual post-command TCP, measured in mm."""
    with np.load(path/'tape.npz') as f:
        cmd = f['commands']
    assert hashlib.sha256(cmd.tobytes()).hexdigest() == hashes['commands']
    quat = cmd[:, 3:7].astype(float)
    w, x, y, z = (quat/np.linalg.norm(quat, axis=1, keepdims=True)).T
    axis = np.column_stack([1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)])
    aim = cmd[:, :3]+.12*axis
    actual = st[1:, 26:29]
    gap_mm = 1000*np.linalg.norm(aim-actual, axis=1)
    return dict(over_50mm=int(np.count_nonzero(gap_mm > 50)),
                step221_mm=[round(float(x0)*1000, 1) for x0 in (aim[220, 0], actual[220, 0])]
                if len(aim) > 220 else None)


def tape(path, task, seed):
    r = read(path/'result.json')
    assert r['seed'] == seed and r['task'] == task and not r['errors']
    with np.load(path/'tape.npz') as f:
        w, st = f['world'], f['states']
    assert len(w) == len(st) == r['steps']+1
    for k, arr in [('world', w), ('states', st)]:
        assert hashlib.sha256(arr.tobytes()).hexdigest() == r['hashes'][k]
    return r, w, st


def aggregate(rows):
    out = {}
    fails = [r for r in rows if not r['x']]
    for who in ('x', 'native', 'auto100', 'react100', 'react180'):
        out[who] = sum(r[who] for r in rows)
    out.update(n=len(rows), failed=len(fails), stable=sum(r['stable'] for r in rows),
               x_only=sum(r['x'] and not r['native'] for r in rows),
               pi_only=sum(r['native'] for r in fails),
               common_native=sum(not r['native'] for r in fails),
               common_react180=sum(not r['react180'] for r in fails),
               repaired185=sum('repair185' in r for r in fails),
               stage=Counter(r['stage'] for r in fails))
    for policy, flags in [('x', 'flags'), ('react180', 'flags180')]:
        metrics = {}
        for label in sorted(set(key for row in rows for key in row[flags])):
            hit = [r for r in rows if label in r[flags]]
            timing = [r[flags][label] for r in hit]
            metrics[label] = dict(fail=sum(not r[policy] for r in hit),
                                  pass_flag=sum(r[policy] for r in hit),
                                  median_step=median(timing) if timing else None)
        out[flags] = metrics
    return out


def audit(h):
    panel = read(h/'mid182/panel.json')
    pool = {(it['t'], it['seed']): it for it in read(h/'recovery185/pool.json')['items']}
    assert len(pool) == 86
    rows, summaries = [], []
    for t, task in enumerate(TASKS):
        group = []
        for p in sorted((h/'native186/scores'/str(t)/'5').glob('*/result.json'),
                        key=lambda x: int(x.parent.name)):
            seed = int(p.parent.name)
            x, w, st = tape(p.parent, task, seed)
            pi, u, q = tape(h/'joint/scores/180000'/str(t)/'5'/str(seed), task, seed)
            assert x['scenes'] == pi['scenes'] and x['text'] == pi['text']
            assert np.allclose(w[0], u[0], atol=1e-5, rtol=0)
            assert not x['reactive'] and x['space'] == 'ee' and x['settle'] == 200
            historic = panel[task]
            a, stage = diagnose(t, w, st)
            b, stage180 = diagnose(t, u, q)
            rec = dict(t=t, seed=seed, x=x['success'], stable=x['success'] and x['stable'],
                       native=historic['native'][str(seed)]['success'],
                       auto100=historic['autonomous'][str(seed)]['success'],
                       react100=historic['reactive'][str(seed)]['success'],
                       react180=pi['success'], stage='ok' if x['success'] else stage,
                       stage180='ok' if pi['success'] else stage180,
                       peak180_mm=b['peak_mm'], flags180=b['flags'], **a)
            if t == 0:
                rec['tracking'] = drawer_tracking(p.parent, st, x['hashes'])
            if (t, seed) in pool:
                demo = pool[t, seed]
                rec['repair185'] = dict(mode=demo['mode'], cut=demo['cut'])
                assert not rec['react180']
            if not rec['x']:
                rec['teacher_source'] = ('pi180_same_scene' if rec['react180'] else
                                         'verified185_same_failure_stage' if 'repair185' in rec and stage == stage180 else
                                         'inspect185_other_stage' if 'repair185' in rec else 'new_teacher')
                rec['checkpoints'] = sorted(set(j for k, j in a['flags'].items() if k != 'reject_early_test'))
            elif rec['stable'] and 'lost_can' in rec['flags'] and rec.get('reclose'):
                rec['teacher_source'] = 'native_self_regrasp'
            group.append(rec)
        summaries.append(aggregate(group))
        rows.extend(group)
    return dict(tasks=TASKS, summaries=summaries, rows=rows)


def check(h, report):
    """Recompute the first flagged step on truncated X tapes and verify the original 185 rules."""
    baseline = read(h/'recovery185/signals.json')
    pairs, trunc = 0, 0
    for x in report['rows']:
        t, seed = x['t'], x['seed']
        if str(t) in baseline:
            old = next((item for item in baseline[str(t)]['flagged'] if item['seed'] == seed), None)
            assert {k: v for k, v in x['flags180'].items() if k != 'lost_can'} == (old['hit'] if old else {})
            pairs += 1
        _, w, st = tape(h/'native186/scores'/str(t)/'5'/str(seed), TASKS[t], seed)
        for key, j in x['flags'].items():
            assert diagnose(t, w[:j+1], st[:j+1])[0]['flags'][key] == j
            assert key not in diagnose(t, w[:j], st[:j])[0]['flags']
            trunc += 1
    return dict(matched_185=pairs, prefix_tests=trunc)


if __name__ == '__main__':
    home = Path(sys.argv[1])
    result = audit(home)
    result['checks'] = check(home, result)
    print(json.dumps(result, separators=(',', ':')))
