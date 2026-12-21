"""Create public, compact replay evidence without images, private paths, or scene assets."""
import json
from collections import Counter
import sys
from pathlib import Path
import numpy as np

def collect(private):
    read=lambda p:json.loads(p.read_bytes())
    root=Path(__file__).parent
    cpu=read(private / 'route142_cpu.json')
    control=read(private / 'route142_sparse.json')
    issued=read(private / 'route142_issued.json')
    extra=read(private / 'route142_four.json')
    extra.update(read(private / 'route142_compact.json'))
    from route142_labels import interpolate,build
    from pool140_index import select
    groups=read(root/'route141_all.json')['previous']['remaining']
    annotation=read(root/'route142_index.json')
    prev=read(root/'pool140d_labels.json')['episodes']
    rows={}
    metric={}
    for key,d in sorted(cpu.items()):
        a=d['job']
        row=dict(group='old_gap' if key in groups else 'release_extra',seed=d['seed'],
                 route=a['route'],reason=a['reason'],cut=a['cut'],end=d['steps'],keep=a['keep'],
                 max_abs_error=d['error'],official=True,stable_and_free=d['inside'] and not d['contact'])
        rows[key]=row
        if not a['keep']:continue
        with np.load(private / 'route142_tapes'/f'{key}.npz',allow_pickle=False) as f:
            row['received_last']=round(float(f['sensors'][-1,-8]),6)
            row['issued_last']=float(f['commands'][-1,6])
            cmd=f['commands'][a['cut']:]
            q=f['sensors'][a['cut'],-14:]
        row['prior_pools']=[r['pool'] for r in prev if r['seed']==row['seed']]
        if key+':issued' in issued:
            test=issued[key+':issued']
            delta=test['channels']
            row['direct']=dict(first=test['first'],official=test['success'],
                         stable_and_free=test['inside'] and test['bits']==0,
                         obj_drawer_mm=round(1000*max(delta[:6]),4),
                         tcp_mm=round(1000*max(delta[6:12]),4),
                         target=max(delta[14:]))
        row['tests']={}
        for mode in ('fine','medium','sparse','executed'):
            test=key+':'+mode
            if test not in control:
                assert a['route']=='release' and mode in ('fine','medium')
                test=key+':sparse'
            result=control[test]
            score=[bool(result['success']),bool(result['inside'] and result['bits']==0)]
            row['tests'][mode]=score
            metric.setdefault(mode,Counter()).update(rows=1,official=score[0],stable_free=score[1])
        for mode in ('no_lower','no_center','no_unload','compact'):
            test=key+':'+mode
            if test not in extra:
                ref='no_lower' if mode=='compact' else 'medium'
                assert np.array_equal(interpolate(q,cmd,a['route'],ref),interpolate(q,cmd,a['route'],mode))
                score=row['tests'][ref]
            else:
                result=extra[test]
                score=[bool(result['success']),bool(result['inside'] and result['bits']==0)]
            row['tests'][mode]=score
            metric.setdefault(mode,Counter()).update(rows=1,official=score[0],stable_free=score[1])
    for mode,stats in metric.items():
        if mode=='executed':continue
        labels=build(private / 'route142_tapes',mode)
        stats['events']=labels['summary']['events']
        stats['candidate_counts']=dict(Counter(len(select(r['targets'],j,r['span'][1],99))
                                               for r in labels['rows'] for j in range(r['span'][1])))
    assert len(cpu)==38 and len(groups)==19 and len(control)==52
    kept={k for k,v in rows.items() if v['keep']}
    assert kept=={v['trace'] for v in annotation['rows']}
    assert len({rows[k]['seed'] for k in kept})==len(kept)==19
    return dict(summary=annotation['summary'],tests=metric,rows=rows)

if __name__=='__main__':
    print(json.dumps(collect(Path(sys.argv[1])),separators=(',',':')))
