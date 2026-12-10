"""Attribute GPU kernels to their actual autograd region and launching operator."""
from collections import Counter,defaultdict
import gzip,json
from pathlib import Path
from size_runtime import B,OUT
from size_official_cohort import save

def analyze(path):
    with gzip.open(path,'rt') as fp:events=json.load(fp)['traceEvents']
    cpus=[e for e in events if e.get('cat') in ('cpu_op','user_annotation') and 'dur' in e]
    parents=defaultdict(list);launch={}
    for e in sorted(cpus,key=lambda x:(x['ts'],-x['dur'])):
        stack=parents[e['tid']]
        while stack and stack[-1]['ts']+stack[-1]['dur']<e['ts']+e['dur']-.01:stack.pop()
        chain=[v['name'] for v in stack]+[e['name']]
        ident=e.get('args',{}).get('External id')
        if ident is not None:
            owner=next((v.split(': ',1)[-1] for v in reversed(chain) if v.startswith('autograd::engine::evaluate_function')),None)
            plain=[v for v in chain[:-1] if v.startswith('aten::')]
            launch[ident]=(e['name'],owner,' > '.join(plain[-3:]),str(e['args'].get('Input Dims',[]))[:135])
        stack.append(e)
    totals=Counter();details=Counter();copies=Counter();casts=Counter()
    bands={'collective':[],'work':[]}
    argtypes={e.get('args',{}).get('External id'):e.get('args',{}).get('Input type',[]) for e in cpus}
    for e in events:
        if e.get('cat') not in ('kernel','gpu_memcpy','gpu_memset') or e.get('ph')!='X':continue
        name,owner,chain,shapes=launch.get(e.get('args',{}).get('External id'),('uncorrelated',None,'',''))
        native=e['name'].lower()
        family=('collectives' if 'nccl' in native else 'copy / conversion' if name in ('aten::copy_','aten::_to_copy','aten::clone') or e['cat']=='gpu_memcpy'
                else 'attention BMM' if name=='aten::bmm' else 'dense GEMM' if name in ('aten::mm','aten::addmm') or any(k in native for k in ('gemm','cutlass','xmma'))
                else 'softmax' if 'softmax' in native else 'elementwise' if any(k in native for k in ('elementwise','pointwise','vectorized')) else 'other')
        if owner and family=='collectives':
            bands['collective'].append((e['ts'],e['ts']+e['dur']))
        if family!='collectives':
            bands['work'].append((e['ts'],e['ts']+e['dur']))
        if not owner:continue
        us=e['dur'];totals[family]+=us
        details[(family,name,owner,shapes)]+=us
        if family=='copy / conversion':
            copies[(owner,chain,shapes)]+=us
            types=argtypes.get(e.get('args',{}).get('External id'),[])
            if name=='aten::copy_' and len(types)>=2:
                casts[(shapes,types[1],types[0])]+=us
    def ranked(count,n):return [[k,round(v/1000,3)] for k,v in count.most_common(n)]
    def duration(intervals):
        end=-float('inf');total=0.
        for a,b in sorted(intervals):
            total+=max(0.,b-max(a,end));end=max(end,b)
        return total
    exposed=duration(bands['work']+bands['collective'])-duration(bands['work'])
    return dict(kernels_summed_ms=ranked(totals,20),operators_ms=ranked(details,28),
                copy_origins_ms=ranked(copies,12),copy_types_ms=ranked(casts,12),
                elementwise_ms=ranked(Counter({k:v for k,v in details.items() if k[0]=='elementwise'}),12),
                collective_union_ms=round(duration(bands['collective'])/1000,3),
                collective_without_other_device_work_ms=round(exposed/1000,3))
if __name__=='__main__':
    root=OUT/'checks/sorting-offload-256-v1/paired'
    results={str(i):analyze(root/f'actual-256-rank-{i}.json.gz') for i in (0,1)}
    save(B/'public/size-sort-256-operators.json',results)
    print(results['0']['kernels_summed_ms'],results['0']['copy_origins_ms'][:4])
