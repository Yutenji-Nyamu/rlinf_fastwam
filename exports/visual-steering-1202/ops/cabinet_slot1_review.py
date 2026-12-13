"""Offline audit of the drawer task expert. No policy changes or teacher calls."""
from collections import Counter
import json
from pathlib import Path
from math import hypot
import numpy as np


def inside(dx, dy, height):
    """Only the geometric part of check_success, in metres."""
    return abs(dx) < .05 and abs(dy) < .05 and .007 < height < .12


class FirstFault:
    """One alert per episode. Update once per executed action in the left-object split.

    No seed, future states, annotations or outcome are inputs. For use in replay;
    after a teacher action the history needs to be re-anchored before reuse.
    """
    def __init__(self, initial_xyz):
        self.start = initial_xyz
        self.closed_at = None
        self.carried = False
        self.slip = self.unsettled = 0
        self.alert = None

    def update(self, step, obj, target, tip, opening, two_fingers):
        if self.alert:
            return None
        x, y, z = obj
        x0, y0, z0 = self.start
        dx, dy = x - target[0], y - target[1]
        wide = max(abs(dx), abs(dy))
        event = None
        if self.closed_at is None:
            if hypot(x - x0, y - y0) >= .06:
                event = 'pushed'
            if opening <= .5:
                self.closed_at = (tip[2], z)
        if self.closed_at is not None and not self.carried:
            hand0, object0 = self.closed_at
            if opening <= .5 and two_fingers and z - object0 > .025:
                self.carried = True
            elif opening <= .5 and tip[2] - hand0 >= .04 and z - object0 < .025:
                event = 'empty_lift'
        if self.carried:
            lost = opening <= .2 and not two_fingers and wide >= .05
            self.slip = self.slip + 1 if lost else 0
            missed = opening > .8 and not inside(dx, dy, z - z0)
            self.unsettled = self.unsettled + 1 if missed else 0
            if self.slip >= 2:
                event = 'carry_lost'
            elif opening > .2 and not two_fingers and wide > .10 and z - z0 < .12:
                event = 'released_outside'
            elif self.unsettled >= 5:
                event = 'settled_off_center'
        if event:
            self.alert = (int(step), event)
            return self.alert
        return None


def intervals(condition):
    changes = np.diff(np.r_[0, condition, 0])
    return [[int(i + 1), int(j)] for i, j in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))]


def audit_case(m, b, fingers):
    obj, drawer, tip, g = m[:, 1:4], m[:, 4:7], m[:, 7:10], m[:, 13]
    two = fingers == 3
    xy = obj[:, :2] - drawer[:, :2]
    ht = obj[:, 2] - b[0, 2]
    geom = (np.abs(xy) < .05).all(1) & (ht > .007) & (ht < .12)
    watch = FirstFault(b[0])
    single = False
    early_open = False
    for j in range(len(m)):
        watch.update(j + 1, obj[j], drawer[j], tip[j], g[j], two[j])
        if watch.carried:
            single |= bool(g[j] > .8 and not geom[j])
            early_open |= bool(g[j] > .2 and np.max(np.abs(xy[j])) > .10)
    return watch.alert, single, early_open


def run():
    from size_runtime import B, EVALUATION
    read = lambda f: json.loads(f.read_bytes())
    folder = B / 'size-ranking-1207/cabinet-cpu45/slot1-final'
    root = EVALUATION / 'cabinet-slot1-final-cabinet-train-origin192-v1/formal/A'
    table = read(B / 'public/cabinet-train-origin192-v1.json')
    score = read(root / 'summary.json')
    assert Path(score['checkpoint']).name == 'global_step_50000'
    assert table['sha256'] == score['language_protocol']
    wrong, misses, failures = [], [], []
    baseline, alert_types = Counter(), Counter()
    actions = 0
    for seed in table['seeds']:
        src = root / f'seed-{seed}'
        init = read(src / 'initial.json')
        result = read(src / 'result.json')
        assert init['checkpoint'] == score['checkpoint'] and not result['interventions']
        assert table['by_seed'][str(seed)]['episode_info']['{a}'] == 'left'
        with np.load(src / 'scorer.npz') as ds:
            m = ds['step_xyz_tcp_grip_qpos']
        with np.load(folder / f'{seed}.npz') as ds:
            assert np.max(ds['error']) == 0
            fingers = ds['mask'][:, 0, 0]
            external = ds['external']
        assert len(m) == len(fingers) == result['steps']
        actions += len(m)
        b = np.asarray(init['xyz'])
        alert, single, early = audit_case(m, b, fingers)
        if result['native_success']:
            baseline['opened_outside_once'] += int(single)
            baseline['opening_far'] += int(early)
            if alert:
                wrong.append([seed, alert])
            continue
        if alert:
            alert_types[alert[1]] += 1
        else:
            misses.append(seed)
        g = m[:, 13]
        close = int(np.argmax(g <= .5))
        release = int(close + np.argmax(g[close:] > .8))
        off = m[:, 1:3] - m[:, 4:6]
        ht = m[:, 3] - b[0, 2]
        geom = (np.abs(off) < .05).all(1) & (ht > .007) & (ht < .12)
        pinch = (fingers == 3) & (g <= .5)
        lifted = pinch & (m[:, 3] - m[close, 3] > .025) & (np.arange(len(m)) >= close)
        category = ('no_pinch' if not pinch.any() else 'no_carry' if not lifted.any()
                    else 'release' if geom.any() else 'offset')
        touch = next((int(t) for t, part, actor in external if actor == 'item'), None)
        failures.append(dict(seed=seed, reason=category, alert=alert, close=close+1,
            closed_pinch=intervals(pinch), cabinet_item_start=touch,
            lift_start=int(np.argmax(lifted)+1) if lifted.any() else None,
            opening_over_08=release+1, within_xyz=intervals(geom),
            xy_at_open_mm=np.round(off[release]*1000, 1).tolist(),
            drawer_max_mm=round(float((b[1, 1]-m[:, 5]).max())*1000, 1)))
    assert len(failures) == 19 and score['success'] == 173 and len(table['seeds']) == 192
    return dict(cohort=table['sha256'], checkpoint='slot1-final-50000', episodes=192, successes=173,
                actions=actions, first_alert=alert_types, alerts_on_success=wrong,
                missed_failures=misses, simple_alerts_on_success=baseline, failures=failures)


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False))
