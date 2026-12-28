"""Recompute GAR 182 style effects from 20 published ZIPs or the run's pairscore.json."""
import io
import json
import sys
from pathlib import Path
from statistics import median
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
TASKS = ['put_object_cabinet', 'handover_block', 'place_can_basket',
         'place_cans_plasticbox', 'scan_object']
STYLES = ['normal', 'fast', 'careful', 'lift_high']


def from_archives(folder):
    import numpy as np
    for base in (HERE.parent, HERE.parent / 'five182'):
        if (base / 'pairscore182.py').exists():
            sys.path.insert(0, str(base))
            break
    from pairscore182 import approach, elevation, twin
    pairs = []
    for t, name in enumerate(TASKS):
        normal = {}
        for ch, style in enumerate(STYLES, 5):
            runs = {}
            with ZipFile(folder / f'{name}-177500-{style}.zip') as volume:
                for item in json.loads(volume.read('index.json')):
                    seed = item['seed']
                    r = json.loads(volume.read(f'{seed}/result.json'))
                    assert r['channel'] == ch and r['seed'] == seed and r['task'] == name
                    assert seed not in runs and not r['errors']
                    with np.load(io.BytesIO(volume.read(f'{seed}/tape.npz')), allow_pickle=False) as z:
                        state, world, cmds = z['states'], z['world'], z['commands']
                    assert len(cmds) == r['steps'] == len(state) - 1 == len(world) - 1
                    runs[seed] = dict(seed=seed, success=int(r['success']), steps=r['steps'],
                        calls=len(r['calls']), limit=r['limit'], instruction=r['text'], source=r['scenes'],
                        pose=np.round(np.r_[state[0, :14], world[0].ravel()], 6),
                        height_cm=elevation(world, t),
                        near=[approach(state[:, 26+7*i:29+7*i], cmds[:, 6+7*i]) for i in (0, 1)])
            assert len(runs) == 192
            if ch == 5:
                normal = runs
            else:
                assert normal.keys() == runs.keys()
                pairs.extend(dict(t=t, style=ch, **twin(normal[s], v)) for s, v in runs.items())
    return pairs


def stats(rows):
    valid = [v for v in rows if v['before'] and v['after']]
    def mid(xs):
        values = [v for v in xs if v is not None]
        return round(float(median(values)), 3) if values else None
    return dict(n=len(rows), normal=sum(x['before'] for x in rows), won=sum(x['after'] for x in rows),
                common=len(valid), gained=sum(not v['before'] and v['after'] for v in rows),
                lost=sum(v['before'] and not v['after'] for v in rows),
                faster=sum(v['steps'] < 0 for v in valid), slower=sum(v['steps'] > 0 for v in valid),
                delta_steps=mid(v['steps'] for v in valid),
                higher=sum((v['cm'] or 0) > 0 for v in valid), delta_cm=mid(v['cm'] for v in valid),
                measured=sum(v['cm'] is not None for v in valid),
                near_steps=[mid(v['near'][i] for v in valid) for i in (0, 1)],
                near_n=[sum(v['near'][i] is not None for v in valid) for i in (0, 1)])


def summarize(pairs):
    assert len(pairs) == 2880 and len({(v['t'], v['style'], v['seed']) for v in pairs}) == len(pairs)
    reference = json.loads((HERE / 'final-choice.json').read_bytes())['counts']
    out = {}
    for t, task in enumerate(TASKS + ['pooled']):
        out[task] = {}
        for ch, style in enumerate(STYLES[1:], 6):
            rows = [p for p in pairs if (task == 'pooled' or p['t'] == t) and p['style'] == ch]
            v = stats(rows)
            if task != 'pooled':
                assert v['n'] == 192 and v['normal'] == reference[task]['177500-normal']
                assert v['won'] == reference[task]['177500-' + style]
            out[task][style] = v
    return out


if __name__ == '__main__':
    data = Path(sys.argv[1])
    pairs = (json.loads(data.read_bytes())['pairs'] if data.is_file() else from_archives(data))
    report = summarize(pairs)
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + '\n')
    print(report['pooled'])
