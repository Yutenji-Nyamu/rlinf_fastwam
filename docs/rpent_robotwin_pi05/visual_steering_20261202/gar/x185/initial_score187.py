"""Summarize only the blind decisions made on the first 160-step draft of each scene."""
from pathlib import Path
from collections import Counter
import statistics,hashlib,json,sys
def tab(folder,n=60):
    read=lambda p:json.loads(p.read_bytes())
    records=[]
    for i in read(folder/'bank.json')[:n]:
        t,seed,side=i['t'],i['seed'],i['policy']
        k=f'{t}-{seed}-{side}'
        first=read(folder/'packets'/k/'view-0.json')
        first['plan']='Current style normal\n'+first['plan']
        h=hashlib.sha256(json.dumps(first,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        p=folder/'v2/spool'/f'{k}.{h}.answer'
        if p.exists():
            a=read(p)
            assert a['input_sha']==h
            fields=[v['target']for v in a['edits']]
            records.append(dict(t=t,s=seed,side=side,decision=a['decision'],style=a['style'],seconds=a['seconds'],fields=fields))
    report={}
    for side in ['pi','x']:
        rows=[r for r in records if r['side']==side]
        changed=[r for r in rows if r['decision']=='edit']
        report[side]=dict(n=len(rows),modified=len(changed),by_task=[sum(r['t']==z for r in changed)for z in range(5)],
           styles=dict(Counter(r['style']for r in changed)),seconds=sum(r['seconds']for r in rows),
           median_s=statistics.median(r['seconds']for r in rows) if rows else None,
           targets=dict(Counter(f for r in changed for f in r['fields'])),asked=sorted(len(r['fields'])for r in changed))
    return dict(summary=report,items=records)
if __name__=='__main__':print(json.dumps(tab(Path(sys.argv[1]))))
