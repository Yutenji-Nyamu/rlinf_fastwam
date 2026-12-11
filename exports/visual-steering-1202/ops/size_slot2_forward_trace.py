"""Attribute real GPU kernels to labelled layers in the controlled slot-2 update."""
from collections import Counter, defaultdict
import argparse
import gzip
import json
from pathlib import Path

from size_slot2_fused_profile import active_ms


def summarize(path):
    with gzip.open(path,'rt') as stream:
        events=json.load(stream)['traceEvents']
    cpu=[e for e in events if e.get('cat') in ('cpu_op','user_annotation','python_function') and 'dur' in e]
    back=[e for e in cpu if e['name'].startswith('autograd::engine::evaluate_function')]
    begin=min(e['ts'] for e in back)
    end=max(e['ts']+e['dur'] for e in back)
    parents=defaultdict(list)
    links={}
    seq_labels=defaultdict(set)
    counts=Counter()
    for ev in sorted(cpu,key=lambda e:(e['ts'],-e['dur'])):
        st=parents[ev['tid']]
        while st and st[-1]['ts']+st[-1]['dur']<ev['ts']+ev['dur']-.01:
            st.pop()
        chain=[*st,ev]
        label=next((v['name'][7:] for v in reversed(chain) if v['name'].startswith('slot37/')),None)
        engine=next((v for v in reversed(chain) if v['name'].startswith('autograd::engine::evaluate_function')),None)
        args=ev.get('args',{})
        phase='forward' if ev['ts']<begin else 'backward' if ev['ts']<=end else 'update'
        if ev['name'].startswith('slot37/'):counts[(phase,label)]+=1
        if label and 'Sequence number' in args and ev['ts']<begin and args['Sequence number']>=0:
            seq_labels[args['Sequence number']].add(label)
        if 'External id' in args:
            links[args['External id']]=(phase,label,engine['args'].get('Sequence number') if engine else None, ev['name'])
        st.append(ev)
    grouped=defaultdict(Counter)
    bands=defaultdict(list)
    forward_compute=[]
    ops=defaultdict(Counter)
    for ev in events:
        if ev.get('cat') not in ('kernel','gpu_memcpy','gpu_memset') or ev.get('ph')!='X':
            continue
        phase,label,seq,op=links.get(ev.get('args',{}).get('External id'),('unattributed',None,None,'uncorrelated'))
        if label is None and phase=='backward' and len(seq_labels.get(seq,()))==1:
            label=next(iter(seq_labels[seq]))
        if label is None:label='other'
        grouped[phase][label]+=ev['dur']
        ops[(phase,label)][op]+=ev['dur']
        bands[phase].append((ev['ts'],ev['ts']+ev['dur']))
        if phase=='forward' and op!='record_param_comms' and 'nccl' not in ev['name'].lower():
            forward_compute.append((ev['ts'],ev['ts']+ev['dur']))
    def ranked(c):return [[k,round(us/1000,3)] for k,us in c.most_common()]
    return dict(device_active_ms={k:active_ms(b) for k,b in bands.items()},
                forward_only_comms_ms=round(active_ms(bands['forward'])-active_ms(forward_compute),2),
                family_ms={k:ranked(c) for k,c in grouped.items()},
                other_forward_ops_ms=ranked(ops['forward','other']),
                norm_backward_ops_ms=ranked(ops['backward','vlm_norm']),
                calls={p+'/'+l:n for (p,l),n in counts.items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cases',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    out={'cases':json.loads((args.cases/'results.json').read_bytes()),
         'selected':json.loads((args.cases/'selected.json').read_bytes()),
         'forward_trace':[summarize(args.cases/f'forward-rank-{r}.json.gz') for r in (0,1)]}
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    for name,r in out['cases'].items():print(name,round(r['median_s'],4),r['exact'],r['active'],r['gradient']['relative_l2'])
    for r in out['forward_trace']:print('forward',r['family_ms']['forward'],'backward RMS',r['norm_backward_ops_ms'][:8])
