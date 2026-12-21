"""Audit the deployed four recovery manifests, extract sparse 14-D action targets.

Arguments: jobs directory, GAR evaluation root, GAR source directory,
and the 27k drawer release's formal/A evaluation directory.
Only the actions at labeled indices and offsets become targets. Full-precision
values are read from Parquet. The JSON contains indices, not training tensors.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import yaml


POOLS = ("retry75", "placement75", "prevent113", "reopen113")
CAMS = ["observation.images.cam_" + c for c in ("high", "left_wrist", "right_wrist")]
WIDTH = {0: 6, 6: 1, 7: 6, 13: 1}


def read(p):
    return json.loads(p.read_bytes())


def manifest(folder):
    cfg = yaml.safe_load(max(folder.glob("launches/*/resolved.yaml")).read_text())
    return read(Path(cfg["data"]["size_manifest"]))


def label(k, action, a, b, meta):
    """Indices are one-based commands. Source span [a,b) maps to a+1 through b."""
    targets = []
    gaps = []

    def add(name, t, offset):
        t = int(t)
        assert a < t <= b
        targets.append((name, t, offset, action[t-1, offset:offset + WIDTH[offset]]))

    def closure(offset, arm, jaw):
        x = action[a:b, offset + 6]
        crossings = np.flatnonzero((x[:-1] > .05) & (x[1:] <= .05))
        assert len(crossings) == 1
        end = int(crossings[0]) + 1
        before = int(np.flatnonzero(x[:end] >= .95)[-1])
        add(arm, a + before + 1, offset)
        add(jaw + "_start", a + before + 1, offset + 6)
        add(jaw + "_end", a + end + 1, offset + 6)
        return a + before + 1, a + end + 1

    stages = meta.get("stages", [])
    marks = {e["kind"]: e["step"] for e in meta.get("events", [])}
    if k in ("retry75", "prevent113"):
        start, end = closure(0, "pick", "close")
        if stages:
            grasp, = [s for s in stages if s["stage"] == "regrasp"]
            lift, = [s for s in stages if s["stage"] == "lift"]
            assert grasp["start"] < start < end <= grasp["stop"] and grasp["bits"] == 3
            assert lift["start"] < b <= lift["stop"]
            gaps.append(grasp["stop"] - end)
        else:
            assert marks["fresh_observation"] == a and marks["lifted"] == b
        add("lift", b, 0)
        if np.max(action[a:b, 13]) >= .95 and action[b-1, 13] <= .05:
            closure(7, "align", "grab")
        for s in stages:
            if s["stage"] == "withdraw" and a < s["stop"] <= b:
                add("withdraw", s["stop"], 0)
    elif k == "placement75":
        trigger = meta["trigger"][1]
        jaw = action[a:b, 6]
        assert jaw[-1] >= .75
        if trigger != "release":
            onset = int(np.flatnonzero(jaw > .05)[0])
            assert onset > 0
            add("place", a + onset, 0)
            add("release_start", a + onset, 6)
        else:
            assert np.all(np.diff(jaw) > 0)
        add("release_end", b, 6)
        for s in stages:
            if s["stage"] == "clear_edge":
                add("clear_edge", s["stop"], 0)
    else:
        opened = int(np.flatnonzero(action[a:b, 13] >= .95)[0]) + a + 1
        add("right_open", opened, 13)
        start, end = closure(7, "align", "grab")
        assert marks["retry_pull"] == a and marks["reopened"] == b and opened < start < end < b
        add("pull", b, 7)
    return sorted(targets, key=lambda t: (t[1], t[2])), gaps


def window(targets, start, stop):
    """Return all candidate labels before choosing any budget."""
    n = min(50, stop-start)
    x = np.zeros((50, 14), dtype=np.float32)
    keep = np.zeros_like(x, bool)
    for role, t, offset, value in targets:
        idx = t - start - 1
        if 0 <= idx < n:
            cell = idx, slice(offset, offset + len(value))
            assert not keep[cell].any()
            x[cell] = value
            keep[cell] = True
    return x, keep


def routing(jobs, src, formal):
    """Check the five selected prompts and read the actual 27k invocation routes."""
    release = src.parent / "drawer192"
    summary = read(release / "summary.json")
    weights = read(release / "training.json")
    assert formal.parents[1].name.startswith(summary["tag"] + "-")
    selected = {}
    for k in ("task", *POOLS):
        job = "prompt-task-256-adamw" if k == "task" else f"slot2-{k}-256-adamw"
        info = weights[k]
        file = jobs / job / "checkpoints" / f"global_step_{info['step']}" / "size_prompt.pt"
        assert sha256(file.read_bytes()).hexdigest() == info["sha256"]
        selected[k] = info["step"]
    routes = {k: [] for k in summary["routes"]}
    calls = 0
    cases = list(formal.glob("seed-*/result.json"))
    for f in cases:
        result = read(f)
        assert result["native_success"] and result["language_protocol"] == summary["cohort"]
        chunks = list(map(json.loads, (f.parent / "chunks.jsonl").read_bytes().splitlines()))
        calls += len(chunks)
        for k in routes:
            if any(k in x["route"] for x in chunks):
                routes[k].append(result["seed"])
    routes = {k: sorted(ids) for k, ids in routes.items()}
    assert routes == summary["routes"] and len(cases) == summary["n"] and calls == summary["calls"]
    return dict(verified_steps=selected, routes=routes, episodes=len(cases), calls=calls)


def compare(jobs, src):
    """Check the original GAR parser, example values, and the formerly excluded suffix."""
    sys.path.insert(0, str(src))
    from label114 import identify
    accepted, tail, examples = [], [], {}
    for k in POOLS:
        pool = manifest(jobs / f"slot2-{k}-256-adamw")
        for i, m in enumerate(pool["recovery"]):
            root = Path(m["root"])
            meta = read(root / "annotations" / f"episode_{i:06d}.json")
            z = pq.ParquetFile(root / f"data/chunk-000/episode_{i:06d}.parquet")
            cols = z.read(columns=["observation.state", "action"], use_threads=False)
            act, state = (np.array(cols[c].to_pylist(), np.float32) for c in ("action", "observation.state"))
            (a, b), = m["spans"]
            try:
                identify(np.vstack((state[a], act[a:b])))
            except (ValueError, AssertionError):
                pass
            else:
                accepted.append([k, i])
            if b < len(act):
                assert np.array_equal(act[b-1:-1], state[b:])
                release = np.flatnonzero((act[b-1:-1, 6] <= .05) & (act[b:, 6] > .05))
                tail.append([k, i, b, len(act), (b+1+int(release[0])) if release.size else None])
            if (k, i) in (("retry75", 0), ("placement75", 1), ("placement75", 8),
                          ("prevent113", 3), ("reopen113", 0)):
                candidates, _ = label(k, act, a, b, meta)
                examples[f"{k}-{meta['seed']}"] = [
                    [role, t, offset, value.astype(float).round(6).tolist()] for role, t, offset, value in candidates]
    return dict(original_parser=accepted, suffix_pool_episode_start_stop_first_open=tail, examples=examples)


def audit(jobs, ev, src, formal):
    all_sets = {k: manifest(jobs / f"slot2-{k}-256-adamw") for k in POOLS}
    base = manifest(jobs / "gar117-guided")
    assert list(base) == ["raw"] and base == manifest(jobs / "gar117-raw")
    assert all(p["raw"] == base["raw"] for p in all_sets.values())
    official = {m["scene"]: m for m in base["raw"]}
    seen = set()
    critical = {}
    for k, p in all_sets.items():
        points = set()
        for m in p["critical"]:
            r = official[m["scene"]]
            assert r["root"] == m["root"] and r["offset"] == m["offset"]
            for a, b in m["spans"]:
                assert 0 <= a < b <= r["spans"][0][1]
                points.update(range(m["offset"]+a, m["offset"]+b))
        critical[k] = points
        seen.update(points)
    bank = ev / "guided-selection"
    runs = {(s["step"], s["budget"]): bank / "rollouts" / s["label"] / "formal/A"
            for s in read(bank / "candidates.json")}
    sets = [{int(f.parent.name[5:]) for f in path.glob("seed-*/result.json")} for path in runs.values()]
    assert len(sets) == 15 and all(group == sets[0] and len(group) == 192 for group in sets)
    ref = runs[44000, 0]
    failed = {seed for seed in sets[0] if not read(ref / f"seed-{seed}/result.json")["native_success"]}
    official_shared = {r["scene"] for r in read(src / "guide111.json")["episodes"] if r["shared"]}
    all_hashes, sup_hashes, states = set(), set(), defaultdict(set)
    counts, summary, results = Counter(), {}, {}
    matched = Counter()
    gaps = []
    for k, p in all_sets.items():
        rows = []
        totals = Counter()
        events = Counter()
        offset = 0
        for i, m in enumerate(p["recovery"]):
            root = Path(m["root"])
            meta = read(root / "annotations" / f"episode_{i:06d}.json")
            seed = meta["seed"]
            counts[seed] += 1
            assert seed in sets[0] and meta["success"] and m["offset"] == offset
            assert m["spans"] == meta["spans"] and len(m["spans"]) == 1
            (a, b), = m["spans"]
            z = pq.ParquetFile(root / f"data/chunk-000/episode_{i:06d}.parquet")
            cols = z.read(columns=["observation.state", "action", "task_index"], use_threads=False)
            act, state = (np.array(cols[key].to_pylist(), np.float32) for key in ("action", "observation.state"))
            n = len(act)
            assert n == meta["stop"] and 0 <= meta["prefix"] <= a < b <= n
            assert act.shape == state.shape == (n, 14) and np.isfinite(act).all() and np.isfinite(state).all()
            assert np.array_equal(act[a:b-1], state[a+1:b])
            assert len(set(cols["task_index"].to_pylist())) == 1
            tasks = {t["task_index"]: t["task"] for t in map(json.loads, (root/"meta/tasks.jsonl").read_bytes().splitlines())}
            text = tasks[cols["task_index"][0].as_py()]
            folder = ref / f"seed-{seed}"
            instr = json.loads((folder / "chunks.jsonl").read_bytes().splitlines()[0])["instruction"]
            with np.load(folder / "input-0000.npz") as saved:
                reset = [saved["model_head"], *saved["wrists"]]
                init_state = np.array_equal(saved["state"], state[0])
            frame = 0
            reset_match = True
            for batch in z.iter_batches(batch_size=32, columns=CAMS, use_threads=False):
                for j in range(batch.num_rows):
                    for c in range(3):
                        entry = batch.column(c)[j].as_py()
                        with Image.open(BytesIO(entry["bytes"]) if entry["bytes"] else root / entry["path"]) as im:
                            im.load()
                            assert im.size == (320, 240) and im.mode == "RGB"
                            if frame == 0:
                                reset_match &= np.array_equal(np.asarray(im), reset[c])
                    frame += 1
            assert frame == n
            matched["reset_rgb"] += int(reset_match)
            matched["reset_state"] += int(init_state)
            matched["instruction"] += int(instr == text)
            matched["all"] += int(reset_match and init_state and instr == text)
            all_hashes.add(sha256(act.tobytes()).digest())
            sup_hashes.add(sha256(act[a:b].tobytes()).digest())
            state[state == 0] = 0
            states[seed].update(row.tobytes() for row in state[a:b])
            labels, gap = label(k, act, a, b, meta)
            gaps.extend(gap)
            events.update(x[0] for x in labels)
            for j in range(a, b):
                x, keep = window(labels, j, b)
                limit = min(50, b-j)
                assert not keep[limit:].any()
                assert np.array_equal(x[:limit][keep[:limit]], act[j:j+limit][keep[:limit]])
                totals["labeled_windows"] += int(keep.any())
                totals["h50"] += int(limit == 50)
            totals.update(frames=n, starts=b-a, prefix=meta["prefix"], pre_span=a-meta["prefix"],
                          after_span=n-b, labels=len(labels))
            offset += n
            rows.append(dict(seed=seed, episode=i, length=n, span=[a, b], handoff=meta["prefix"],
                             trigger=meta["trigger"][1], reset=[int(reset_match), int(init_state), int(instr == text)],
                             labels=[[r,t,col] for r,t,col,_ in labels]))
        results[k] = rows
        summary[k] = dict(episodes=len(rows), seeds=len({r["seed"] for r in rows}), critical=len(critical[k]),
                          **totals, events=dict(events))
    probes = coincidences = 0
    for path in runs.values():
        for seed, bank_states in states.items():
            for f in (path/f"seed-{seed}").glob("input-*.npz"):
                with np.load(f) as z:
                    state = z["state"].astype(np.float32)
                    state[state == 0] = 0
                    coincidences += int(state.tobytes() in bank_states)
                    probes += 1
    return dict(drawer192=routing(jobs, src, formal), comparison=compare(jobs, src),
                gar_groups=len(sets), eval_scenes=len(sets[0]), raw=len(official),
                raw_starts=sum(m["spans"][0][1] for m in official.values()), critical_union=len(seen),
                critical_shared_retry_prevent=critical["retry75"] == critical["prevent113"],
                recovery_seeds=len(counts), shared_eval=sorted(set(counts) & sets[0]),
                shared_official=sorted(set(counts) & official_shared), failed44=sorted(failed),
                shared_failed44=sorted(set(counts) & failed),
                multi={s:n for s,n in counts.items() if n>1}, action_arrays=len(all_hashes),
                supervised_arrays=len(sup_hashes), reset44=dict(matched),
                gar_call_inputs=probes, equal_supervised_state=coincidences,
                legacy_close_to_stage_end=dict(Counter(gaps)), summary=summary, episodes=results)


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:]))))
