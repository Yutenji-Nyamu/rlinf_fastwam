"""Precommit 25 percent of each bank without importing any outcome data."""
from pathlib import Path
import collections,hashlib,json
def select(splits,banks):
    rows=[]
    for s,b in zip(splits,banks,strict=True):
        t=b['task']
        marks={i['seed']:i['mark'] for i in s['items']}
        order=[x[0] for x in b['ordered']]
        assert t==s['task'] and len(marks)==len(set(order))==192 and set(marks)==set(order)
        counts=collections.Counter(marks.values())
        sizes={k:n//4 for k,n in counts.items()}
        for k in sorted(counts,key=lambda k:(-(counts[k]%4),k!='new',k))[:48-sum(sizes.values())]:
            sizes[k]+=1
        def key(i):
            return hashlib.sha256(f'gar182-midpoint-v1/{t}/{i}'.encode()).digest()
        seeds=[]
        for k,n in sizes.items():
            seeds.extend(sorted((i for i in marks if marks[i]==k),key=key)[:n])
        seeds.sort(key=key)
        assert len(set(seeds))==48
        rows.append(dict(task=t,sha256=b['sha256'],seeds=seeds,marks=[marks[i] for i in seeds],counts=sizes))
    assert len(rows)==5
    return rows
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    rows=select(*(json.loads((root/(k+'182.json')).read_bytes()) for k in ('splits','banks')))
    print(json.dumps(rows,indent=1))
