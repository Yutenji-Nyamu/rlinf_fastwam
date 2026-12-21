"""Critical device on each 96-trial wave. Batch timestamps are recorded after a forward pass."""
from pathlib import Path
import json,sys


def measure_path(root):
    root=Path(root)
    d=root/'rollouts'/json.loads((root/'selected.json').read_bytes())['label']/'formal/A'
    def items(card):
        logs=[json.loads(v)for v in (d/f'batches-g{card}.jsonl').read_bytes().splitlines()]
        for wave in sorted(d.glob(f'wave-*-g{card}.json')):
            info=json.loads(wave.read_bytes())
            t0=int(wave.name.split('-')[1])/1e9
            end=t0+info['seconds']
            rows=[b for b in logs if t0<=b['time']<=end]
            first=rows[0]['time']-rows[0]['seconds']
            last=rows[-1]['time']
            tail=[r for r in rows if any(a['call']>8 for a in r['requests'])]
            last400=max(b['time']for b in rows if any(a['call']<=8 for a in b['requests']))
            requests=sum(len(b['requests'])for b in rows)
            busy=sum(b['seconds']for b in rows)
            yield dict(end=end,card=card,batches=len(rows),requests=requests,per_batch=round(requests/len(rows),3),
                       total=round(last-first,3),service=round(busy,3),outside_service=round(last-first-busy,3),
                       after_final_400=round(last-last400,3),batches_over400=len(tail),
                       calls_over400=sum(v['call']>8 for r in tail for v in r['requests']))
    out=[]
    for a,b in zip(*map(items,[5,6])):
        chosen=max([a,b],key=lambda d:d['end'])
        del chosen['end']
        out.append(chosen)
    assert len(out)==2
    return out


if __name__=='__main__':
    print(json.dumps([measure_path(v)for v in sys.argv[1:]]))
