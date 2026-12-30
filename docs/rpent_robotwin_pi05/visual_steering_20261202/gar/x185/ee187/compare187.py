"""Compare request identity before comparing the two planning paths."""
from pathlib import Path
import json
from statistics import median
ROOT=Path(__file__).resolve().parent

def main():
    data=[json.loads((ROOT/f'{name}-plan.json').read_bytes())for name in ('stock','fixed')]
    stock,fixed=[d['rows']for d in data]
    def keys(rows):return [(r['step'],r['side'],r['request'])for r in rows]
    assert len(stock)==16 and keys(stock)==keys(fixed)
    out=dict(matched_inputs=len(stock))
    for name,rows in [('stock',stock),('fixed',fixed)]:
        attempts=[p for r in rows for p in r['attempts']]
        out[name]=dict(identical=sum(r['equal']for r in rows),solved=sum(p['status']=='Success'for p in attempts),
                       attempts=len(attempts),median_seconds=median(p['seconds']for p in attempts))
    a,b=[[r['attempts'][0]for r in v]for v in [stock,fixed]]
    out['cross_first_attempt_matches']={k:sum(i[k]==j[k]for i,j in zip(a,b)) for k in ['out','length','status']}
    target=ROOT/'compare.json'
    target.write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
