"""Decompose full 192-episode two-card drawer jobs from producer timestamps."""
from pathlib import Path
from statistics import mean
import json
from size_runtime import EVALUATION

def read(path):
    return json.loads(path.read_bytes())

def analyze(folder):
    records={}
    for card in (5,6):
        batches=list(map(json.loads,(folder/f'batches-g{card}.jsonl').read_bytes().splitlines()))
        waves=sorted(folder.glob(f'wave-*-g{card}.json'))
        for idx,path in enumerate(waves):
            r=read(path)
            t0=int(path.name.split('-')[1])*1e-9
            seeds=set(r['completed'])
            assert r['code']==0 and not r['invalid'] and not r['stalled']
            workers=[]
            for log in folder.glob(path.stem+'-*.log'):
                with log.open('rb')as file:
                    file.seek(max(0,log.stat().st_size-400))
                    tail=file.read().splitlines()
                row=json.loads(tail[-1])
                assert not row['failed']
                workers.append(row['started'])
            assert len(workers)==r['lanes'] and sum(workers)==len(seeds)
            selected=[b for b in batches if b['requests'][0]['seed'] in seeds]
            assert all(x['seed']in seeds and x['numerical_width']==16 for b in selected for x in b['requests'])
            # Batch log records server timestamp, phase boundaries are approximate.
            first=min(b['time']for b in selected)
            last=max(b['time']for b in selected)
            assert t0 < first <= last <= t0+r['seconds']
            row=dict(card=card,requested=r['requested'],n=len(seeds),peak=r['peak_mib'],
                workers=sorted(workers),total=r['seconds'],first=first-t0,middle=last-first,
                tail=t0+r['seconds']-last,policy_s=sum(b['seconds']for b in selected),
                policy_batches=len(selected),samples=sum(len(b['requests'])for b in selected))
            records.setdefault(idx,[]).append(row)
    assert sum(r['n']for pair in records.values()for r in pair)==192
    return records

def main():
    out={}
    for root in sorted(EVALUATION.glob('cabinet-*-cabinet-train-origin192-v1/formal/A')):
        name=root.parents[1].name.removeprefix('cabinet-').removesuffix('-cabinet-train-origin192-v1')
        if not name.startswith(('fixed73-','placement75-','retry75-')):continue
        out[name]=analyze(root)
    stats={}
    for label,arm in [('old',[v for k,v in out.items()if k.startswith('fixed73-')]),('recent',[v for k,v in out.items()if not k.startswith('fixed73-')])]:
        sums={key:mean(sum(max(pair,key=lambda r:r['total'])[key]for pair in row.values())for row in arm)
              for key in ('total','first','middle','tail','policy_s','policy_batches','samples')}
        sums['wave3']=mean(max((r['total']for r in v.get(2,[])),default=0) for v in arm)
        sums['second_trimmed']=sum(48-r['n']for v in arm for r in v[1])
        sums['first_trimmed']=sum(48-r['n']for v in arm for r in v[0])
        sums['runs']=len(arm)
        sums['halves']=[dict(n=[r['n']for v in arm for r in v[idx]],
                          peak_avg=mean(r['peak']for v in arm for r in v[idx]),
                          peak_max=max(r['peak']for v in arm for r in v[idx])) for idx in (0,1)]
        stats[label]=sums
    return dict(summary=stats,runs=out)

if __name__=='__main__':
    print(json.dumps(main()))
