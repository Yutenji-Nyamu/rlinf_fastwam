"""Summarize successful, locally retained V2 receipts. Does not read or export account identifiers."""
from pathlib import Path
from collections import Counter
from statistics import median
import json,struct,sys,datetime
def summarize(p):
    receipts=[f for f in p.glob('*/*/result.json') if f.is_file()]
    assert receipts
    records=[];sizes=Counter();models=Counter()
    for f in receipts:
        r=json.loads(f.read_bytes())
        t=r['usage']
        if not t:continue
        shapes=tuple(struct.unpack('>II',i.read_bytes()[16:24])for i in sorted(f.parent.glob('*.png')))
        sizes[str(shapes)]+=1
        models[r['model']]+=1
        records.append((r['decision'],dict(**t,seconds=r['seconds'],characters=len((f.parent/'input.txt').read_text(encoding='utf8')))))
    def stats(rows):
        a={'n':len(rows)}
        for k in ('input_tokens','output_tokens','cached_input_tokens','cache_write_input_tokens','reasoning_output_tokens','characters','seconds'):
            ns=sorted(r.get(k,0)for r in rows)
            if ns:a[k]=dict(total=round(sum(ns),2),median=median(ns),p90=ns[int((len(ns)-1)*.9)],max=max(ns))
        return a
    return dict(at=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),files=len(receipts),models=models,sizes=sizes,
        totals=stats([r for _,r in records]),by_action={k:stats([r for j,r in records if j==k])for k in ('accept','edit')})
if __name__=='__main__':
    d=summarize(Path(sys.argv[1]))
    Path(sys.argv[2]).write_bytes((json.dumps(d,ensure_ascii=False,indent=1)+'\n').encode())
    print(d['at'],d['models'],d['sizes'],d['totals'])
    for k,s in d['by_action'].items():print(k,s['n'],s.get('seconds'))
