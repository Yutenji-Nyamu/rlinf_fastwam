"""Offline comparison of expert markers and markers available at fixed-policy decision times."""
from collections import Counter
import json
from pathlib import Path

from label114 import labels

ROOT = Path(__file__).resolve().parent
H = 50


def read(name):
    return json.loads((ROOT / name).read_bytes())


def times(events, start):
    return sorted((t-start, name) for t, name in events if start < t <= start+H)


def key(events):
    return " ".join(sorted(n for _, n in events)) or "-"


def summary(groups):
    return dict(windows=len(groups), count_hist=dict(sorted(Counter(map(len, groups)).items())),
                combinations=dict(sorted(Counter(map(key,groups)).items())))


def prefix(order):
    # Absolute steps, indexed from 1. Reach lasts 88 actions. Open lasts 139.
    # Keep the pre-close open value and the end of closing as in count114.
    before = {"lift_first":88, "open_before_lift":64}[order]
    return sorted([(31,"approach"), (49,"pick"), (49,"close_start"),
                   (64,"close_end"), (88 if before==88 else 227,"lift")] +
                  [(before+t, name) for t,name in
                   [(52,"front"),(65,"align"),(67,"grab_start"),(81,"grab_end"),(131,"pull")]])


def scheduled(row):
    # A placement plan is not available before the end of the 227-step prefix.
    # A new plan can terminate the previous segment before its due time.
    for issue, names, offsets in row["events"]:
        assert len(names.split("+"))==len(offsets)
        # In closed loop release is a direct command. Do not feed it to earlier windows.
        targets = [(227+issue+dt, role) for dt,role in zip(offsets,names.split("+"))]
        yield 227+issue, targets


def main():
    expert = read("label114.json")
    lengths = read("index112.json")["episodes"]
    windows, fixed, carry_spacing, gap, lift_delay = [],[],[],[],[]
    for row, meta in zip(expert["events"], lengths):
        assert row["episode"]==meta["episode"]
        spans=row["spans"]
        assert spans["close"][1]<spans["front"][0]<spans["pull"][1]<spans["lift"][0]
        gap.append(spans["front"][0]-spans["close"][1])
        lift_delay.append(spans["lift"][0]-spans["pull"][1])
        carry_spacing.append(spans["place"][1]-spans["lift"][1])
        events = [g for group in labels(spans) for g in group]
        windows.extend(times(events,t) for t in range(meta["starts"]))
        fixed.extend(times(events,t) for t in range(0,meta["starts"],H))
    assert len(windows)==expert["windows"] and len(lengths)==50
    assert [Counter(map(len,windows))[k] for k in range(5)] == expert["available"]
    freq=Counter(map(key,windows))
    plans={}
    for order in ("lift_first","open_before_lift"):
        info=[]
        stem=prefix(order)
        for t in range(0,227,H):
            visible=times(stem,t)
            info.append(dict(first=t+1, through=min(t+H,227), targets=visible,
                             expert_same_set=freq[key(visible)],
                             expert_superset=sum(set(key(visible).split())<=set(key(w).split()) for w in windows)))
        plans[order]=info
    rows=read("guide114.json")["clear_end"]
    assert len({r["seed"] for r in rows})==len(rows)==192
    issued, retrospective, inaccessible = [], [], Counter()
    for row in rows:
        decisions=list(scheduled(row))
        assert decisions[0]==(227, [(237,"clear"), (263,"lower")])
        assert decisions[-1][0]+1==row["release"]+227 and row["ok"]
        for t,events in decisions:
            issued.append(times(events,t))
        for t in range(0,row["steps"],H):
            all_targets=prefix("lift_first") + [v for _,vs in decisions for v in vs]
            retrospective.append(times(all_targets,t))
            for issue, targets in decisions:
                if issue>t:
                    inaccessible.update(name for _, name in times(targets,t))
    short=Counter()
    for row in rows:
        first_change=row["events"][1][0]
        short["step36_issued_before_change" if first_change>=36 else "step36_cut_off"]+=1
    return dict(
        expert_all=summary(windows), expert_from_step1=summary(fixed),
        expert_gap_after_closing=[min(gap),max(gap)],
        expert_lift_start_after_pull=[min(lift_delay),max(lift_delay)],
        expert_place_after_lift_end=[min(carry_spacing),max(carry_spacing)],
        prefix_by_order=plans, live_placement_decisions=summary(issued),
        live_prefix_and_placement=summary([times(prefix("lift_first"),t) for t in range(0,227,H)]*192 + issued),
        change_after_step=dict(sorted(Counter(row["events"][1][0] for row in rows).items())),
        retrospective_every_50=summary(retrospective),
        impossible_at_window_start=dict(inaccessible), initial_lower=dict(short),
        no_marker_if_open_starts_block=len(times(prefix("lift_first"),88))==0,
        max_expert_markers=max(map(len,windows)), examples={"expert_0":[times([g for group in labels(expert["events"][0]["spans"]) for g in group],t) for t in range(0,lengths[0]["starts"],H)],
          "live":[{"seed":r["seed"],"decisions":[[t,vs] for t,vs in scheduled(r)]}for r in rows if r["seed"] in [0,1891]]})


if __name__=="__main__":
    print(json.dumps(main(), indent=2))
