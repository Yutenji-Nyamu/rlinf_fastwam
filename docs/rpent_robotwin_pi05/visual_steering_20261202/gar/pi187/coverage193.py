"""Score after the rollouts have finished. Previous results never enter the reviewer."""
from collections import Counter
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
TAGS = ('brief','refine','anchor','repeat','production','pivot')
GROUPS = ('untested','spot','kept','gained','lost','variable','review','prior','added')

def build(root=HERE):
    from ledger192 import matched
    records = json.loads((root / 'traces192.json').read_bytes())['rows']
    repairs = json.loads((root / 'repair192.json').read_bytes())
    prior = {(r[0], r[1]) for r in repairs['prior']}
    added = {(r['t'], r['seed']) for r in repairs['rows']}
    assert not prior & added
    rows = []
    for row in records:
        key = row['task'], row['seed']
        orig = int(row['original']['success'])
        seen = [row[k]['success'] for k in TAGS if k in row]
        fixed = None
        if 'brief' not in row:
            assert orig and row['mode']=='held' and all(seen)
            group = 'spot' if seen else 'untested'
        else:
            fixed = int(matched(row)['success'])
            if fixed: group = 'kept' if orig else 'gained'
            elif orig: group = 'lost'
            elif any(seen): group = 'variable'
            elif key in prior: group = 'prior'
            elif key in added: group = 'added'
            else:
                assert row['mode']=='rules'
                group = 'review'
        rows.append([*key, group, orig, fixed, len(seen), int(bool(seen) and any(seen))])
    rows.sort()
    assert len(set((r[0],r[1]) for r in rows)) == len(rows) == 240
    assert Counter(r[0] for r in rows) == {t:48 for t in range(5)}
    assert Counter(r[2] for r in rows) == dict(zip(GROUPS,[172,4,12,21,9,4,2,8,8]))
    assert sum(r[5] for r in rows)==163 and sum(r[3] for r in rows)==197
    return dict(columns=['task','seed','group','original_100k','round5_or_null','retests','any_retest_win'],rows=rows)

def report(out, reference=None):
    if reference is None:
        reference = json.loads((HERE / 'coverage193.json').read_bytes())
    paired = []
    for t,seed,group,old,fifth,_,_ in reference['rows']:
        result = json.loads((out / f'{t}-{seed}-pi/result.json').read_bytes())
        assert (result['t'],result['seed'])==(t,seed)
        paired.append([t,seed,group,old,fifth,int(result['success']),result['calls']])
    def score(rows):
        return dict(n=len(rows),before=sum(r[3] for r in rows),now=sum(r[5] for r in rows),
                    gained=sum(r[5]>r[3] for r in rows),lost=sum(r[5]<r[3] for r in rows),
                    calls=sum(r[6] for r in rows))
    return dict(against='pi187-100k-official',overall=score(paired),
                groups={k:score([r for r in paired if r[2]==k]) for k in GROUPS},
                tasks=[score([r for r in paired if r[0]==t]) for t in range(5)],
                columns=['task','seed','group','original_100k','round5_or_null','current','calls'], rows=paired)

if __name__ == '__main__':
    print(json.dumps(build(),separators=(',',':')))
