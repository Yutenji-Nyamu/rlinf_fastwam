"""Join locally saved model responses with server history before averaging per scored trial.
Writes counts only. No user account data, observation or prompt content is exported."""
import json
from pathlib import Path
from collections import Counter, defaultdict

def totals(responses):
    keys=('input_tokens','cached_input_tokens','output_tokens')
    n={k:sum(v[k] for v in responses) for k in keys}
    return dict(calls=len(responses),**n,uncached=n['input_tokens']-n['cached_input_tokens'])

def reconcile(cache,server):
    by_protocol=defaultdict(list)
    received={}
    for res in Path(cache).glob('*-*/'+'?'*64+'/result.json'):
        row=json.loads(res.read_bytes())
        tag=row['input_sha']
        assert tag==res.parent.name and tag not in received
        key=res.parents[1].name
        proto=row.get('protocol') or 'no_tag'
        side=key.rsplit('-',1)[1]
        received[tag]=(key,proto,row['usage'])
        by_protocol[proto+'_'+side].append(row['usage'])
    extra={}
    for side,episodes in server.items():
        found=set()
        for key,items in episodes.items():
            for tag,usage in items:
                name,proto,pc=received[tag]
                assert name==key and proto=='onepass187' and tag not in found
                assert all(usage[k]==pc[k] for k in ('input_tokens','cached_input_tokens','output_tokens'))
                found.add(tag)
        missing=[(name,usage)for tag,(name,proto,usage) in received.items()
                 if proto=='onepass187' and name.endswith('-'+side) and tag not in found]
        extra[side]=dict(matched=len(found),complete=len(episodes),outside=totals([r for _,r in missing]),
                         by_scene=dict(Counter(key for key,_ in missing)),
                         without_completed_case=sum(int(key not in episodes) for key,_ in missing))
    return dict(onepass=extra,protocols={k:totals(v)for k,v in by_protocol.items()},
                unique_requests=totals([v for _,_,v in received.values()]))
