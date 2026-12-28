"""Replay real 185 reviewer edits using an existing pinned mid182 service. No scheduling."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys

import numpy as np

M = Path(__file__).resolve().parent
G = M.parent
MID = G/'handoff182/mid182'
CK = MID/'pinned/global_step_100000'
C = Path('/data2')/Path.home().name/'gar183'
REV = 'f083c088545ea5e4d5a345b49a983e15b9c70c68a46cf6007540c885d7714065'
read = lambda p: json.loads(p.read_bytes())


def convert(model, guides, compatible=False):
    """Turn the IK-validated edits into native sparse goals and their raw dense equivalent."""
    limit = 4 if model == 'fast' else (2 if compatible else 1)
    if model not in ('pear', 'fast') or not 1 <= len(guides) <= limit:
        raise ValueError('invalid edit count')
    if model == 'pear' and len(guides) == 2:
        a, b = guides
        if a['slot_1based'] != b['slot_1based'] or (a['column_0based'], b['column_0based']) not in ((0,6), (7,13)):
            raise ValueError('PEAR requires one joint pose/opening correction')
    goals = []
    y = np.zeros((160, 14), np.float32)
    mask = np.zeros_like(y, bool)
    for d in guides:
        s, c = d['slot_1based'], d['column_0based']
        if type(s) is not int or not 1 <= s <= 160 or type(c) is not int or c not in (0, 6, 7, 13):
            raise ValueError('invalid control location')
        n = 1 if c in (6, 13) else 6
        v = np.asarray(d['values'], dtype=float)
        k = s-1, slice(c, c+n)
        if v.shape != (n,) or not np.isfinite(v).all() or mask[k].any():
            raise ValueError('invalid or overlapping goal')
        if n == 1 and not 0 <= v[0] <= 1:
            raise ValueError('invalid opening')
        y[k], mask[k] = v, True
        goals.append(dict(role='review_'+model, slot=s, offset=c, values=v.tolist()))
    if not np.isfinite(y).all():
        raise ValueError('request exceeds float range')
    return goals, y, mask


def cases(mid=MID, root=C, compatible=False, compact=False):
    """Read only the blinded mapping, saved GAR input and reviewer outputs. Do not use outcome labels."""
    src = root/'blind185a'
    keys = read(src/'inputs/index.json')
    mapping = read(src/'answers/index.json')['mapping']
    if len(keys) != 28 or set(keys) != set(mapping) or len(mapping) != 28:
        raise ValueError('incomplete review index')
    assert read(mid/'pinned.json')['sha256'] == REV
    for key in keys:
        assert re.fullmatch('[0-9a-f]{12}', key)
        seed, t = (mapping[key][v] for v in ('seed', 't'))
        assert t in (0, 160)
        k = t//160
        path = mid/'autonomous/100000/0/5'/str(seed)
        meta = read(path/'result.json')
        assert meta['checkpoint'] == REV and not meta['errors'] and meta['seed'] == seed
        assert not (path/'reaction.jsonl').read_text().strip()
        assert meta['calls'][k]['start'] == t and meta['calls'][k]['raw'] == [k, k+1]
        req = meta['events'][k]['request']
        noise = int.from_bytes(hashlib.sha256(f"put_object_cabinet:{seed}:{k+1}".encode()).digest()[:8], 'big') % (2**63-1)
        assert req['task'] == 'put_object_cabinet' and req['noise_seed'] == noise
        assert req['seed'] == seed and req['call'] == k+1
        assert req['gar'] == dict(channel=5, budget=4, phase='proposal', available=0, goals=[])
        with np.load(src/'inputs'/key/'visible.npz') as v, np.load(path/'tape.npz') as z:
            rgb, state, raw = v['rgb'], v['state'], v['proposal']
            assert np.array_equal(rgb, z['images'][k]) and np.array_equal(state, z['states'][t])
            assert np.array_equal(raw, z['raw'][k]) and raw.shape == (160, 14)
        if compact and compatible: raise ValueError("use one trial at a time")
        for model in (('pear',) if compact else ('pear', 'fast')):
            base = root/('blind185-compact' if compact else 'blind185-geometry')/model/(key+'.json')
            file = root/'blind185-compatible'/model/(key+'.json') if compatible else base
            row = read(file) if file.is_file() else dict(verdict='pending')
            if compatible and file.is_file():
                assert row['source_sha256'] == hashlib.sha256(base.read_bytes()).hexdigest()
            verdict = row['verdict']
            if verdict not in ('edit', 'accept', 'invalid', 'pending'):
                raise ValueError(verdict)
            if verdict != 'edit':
                yield verdict, None
                continue
            goals, target, mask = convert(model, row['guides'], compatible)
            changed = dict(req, gar=dict(req['gar'], phase='repair', available=len(goals), goals=goals))
            yield 'edit', dict(model=model, key=key, seed=seed, start=t, text=meta['text'],
                               rgb=rgb, state=state, original=raw, before=req, after=changed,
                               target=target, mask=mask)


def replay(client, case, dest):
    """Paired inference only. Never combine two drafts from a changed trajectory."""
    from robots.robotwin.pi05 import policy_input
    views = {name: dict(rgb=x) for name, x in zip(('head', 'left_wrist', 'right_wrist'), case['rgb'])}
    packed = policy_input(dict(views=views, robot_state=dict(qpos_target14=case['state'][:14]),
                               task_language=case['text']))
    def predict(req):
        answer = client.predict(dict(packed, _collection_request=req))
        assert answer['request'] == req
        audit = answer['gar_audit']
        assert audit['style'] == 'normal' and audit['cfg'] == 1 and audit['steps'] == 1
        assert audit['cells'] == (int(case['mask'].sum()) if req['gar']['goals'] else 0)
        a = np.asarray(answer['action'])
        assert a.shape == (160,14) and np.isfinite(a).all()
        return a
    baseline = predict(case['before'])
    drift = float(np.max(abs(baseline-case['original'])))
    if not np.array_equal(baseline, case['original']):
        raise ValueError(f"{case['key']}: original replay mismatch {drift:g}; skip edit")
    edited = predict(case['after'])
    y, mask = case['target'], case['mask']
    rows = []
    for goal in case['after']['gar']['goals']:
        c = goal['offset']
        loc = goal['slot']-1, slice(c, c+len(goal['values']))
        degrees = c in (0, 7)
        def err(action):
            e = action[loc] - y[loc]
            return float(np.mean(abs(np.rad2deg(e) if degrees else e)))
        rows.append(dict(slot=goal['slot'], column=c, unit='deg' if degrees else 'opening',
                         baseline_mae=err(baseline), edited_mae=err(edited)))
    name = case['model']+'-'+case['key']
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest/(name+'.npz'), baseline=baseline, edited=edited, target=y, mask=mask)
    report = dict(seed=case['seed'], start=case['start'], checkpoint=REV, model=case['model'],
                  key=case['key'], request=case['after'], original_max_error=drift, goals=rows)
    (dest/(name+'.json')).write_text(json.dumps(report, indent=2))
    return report


def main():
    from collections import Counter
    cli = argparse.ArgumentParser()
    cli.add_argument('--service', type=Path, help='active eval182.servers output directory; omit for read-only check')
    cli.add_argument('--port', type=int, choices=(58205, 58206), default=58205)
    cli.add_argument('--compatible', action='store_true', help='use geometry reviews with lossless pose+opening splits')
    cli.add_argument('--partial', action='store_true', help='diagnose completed compatible responses only')
    args = cli.parse_args()
    if args.partial and not args.compatible:
        cli.error('--partial requires --compatible')
    counts = Counter()
    edits = []
    for verdict, row in cases(compatible=args.compatible):
        counts[verdict] += 1
        if row is not None:
            edits.append(row)
    print(dict(counts), flush=True)
    if not args.service:
        return
    folder = 'blind185-compatible' if args.compatible else 'blind185-geometry'
    if not args.partial and (counts['pending'] or not (C/folder/'summary.json').exists()):
        raise RuntimeError('second review incomplete')
    if not edits:
        return
    setup = read(args.service/'model.json')
    assert setup['name'] == CK.name and setup['sha256'] == REV and args.port in setup['ports']
    sys.path[:0] = [str(G/'eval182ext'), str(G.parents[2]/'rpent'), str(G.parents[2]/'inference')]
    from bind174 import contract
    from robots.robotwin.pi05 import Pi05VLAClient
    from rpent.utils.rpc.http_rpc import HttpRpcClient
    contract()
    client = Pi05VLAClient(HttpRpcClient(f'http://127.0.0.1:{args.port}'))
    client.validate_contract()
    dest = 'reviews-compatible' if args.compatible else 'reviews'
    if args.partial:
        dest += '-partial'
    for row in edits:
        print(replay(client, row, args.service/dest), flush=True)


if __name__ == '__main__':
    main()
