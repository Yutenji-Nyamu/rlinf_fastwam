"""Read only completed GAR midpoint profiles. Scores are always paired by original seed."""
import json
from pathlib import Path

def read(p):
    return json.loads(p.read_bytes())

def report(folder):
    data=read(folder/'panel.json')
    tasks=read(Path(__file__).with_name('halfseeds182.json'))
    modes={'reactive':'scores','autonomous':'autonomous'}
    out={'tasks':{},'calls':0,'requests':0,'width12':0,'compared':0,'different':0,'branch_steps':0,
         'gpu_peak_mib':[0,0],'workers_with_errors':0,'min_host_gib':None,'phase_seconds':{},'seconds':{}}
    out['load_seconds']=round(read(folder/'scores/100000/model.json')['seconds'],2)
    for t,b in enumerate(tasks):
        name=b['task']
        allrows=data[name]
        keys={str(k)for k in b['seeds']}
        assert len(keys)==48 and set(modes)<=allrows.keys()
        def scores(subset):
            def gain(x,y):
                return sum(allrows[x][k]['success'] and not allrows[y][k]['success']for k in subset)
            return dict(n=len(subset),success={m:sum(row[k]['success'] for k in subset)for m,row in allrows.items()},
                gained=gain('reactive','autonomous'),lost=gain('autonomous','reactive'))
        new={str(k)for k,v in zip(b['seeds'],b['marks'])if v=='new'}
        row=out['tasks'][name]=dict(all=scores(keys),unseen=scores(new),seconds={},steps={})
        for m,r in allrows.items():
            assert set(r)==keys
            assert [r[str(k)]['mark']for k in b['seeds']]==b['marks']
            if m not in modes:continue
            root=folder/modes[m]/'100000'/str(t)
            p=read(root/'profile.json')
            c,=p['conditions']
            assert p['total']==48 and p['lanes']==24 and c['success']==row['all']['success'][m]
            assert p['shared_total']==48  # Historical split runs only. Never double-count a shared wave.
            row['seconds'][m]=p['wall']
            row['steps'][m]=sum(v['steps']for v in r.values())
            out['seconds'][m]=round(out['seconds'].get(m,0)+p['wall'],2)
            out['gpu_peak_mib']=[max(x,y)for x,y in zip(out['gpu_peak_mib'],p['peak_mib'])]
            out['workers_with_errors']+=p['affected']
            out['min_host_gib']=min(out['min_host_gib']or p['min_host'],p['min_host'])
            for a,k in [('calls','calls'),('requests','requests'),('compared','compares'),('different','unequal')]:
                out[a]+=c[k]
            out['width12']+=c['widths'].get('12',0)
            for seed in keys:
                case=root/'5'/seed
                record=read(case/'result.json')
                assert record['seed']==int(seed)and record['scenes']==b['sha256'] and record['errors']==0
                assert (record['success'],record['steps'])==(r[seed]['success'],r[seed]['steps'])
                if m=='autonomous':
                    assert not (case/'reaction.jsonl').stat().st_size and 'carried'not in record
                elif t:
                    assert record['steps']==record['carried']['accepted']
                    out['branch_steps']+=record['steps']
                for k in ('reset_s','pixels_s','preview_s','execution_s','policy_s','wall'):
                    d=out['phase_seconds']
                    d[k]=d.get(k,0)+record[k]
    out['phase_seconds']={k:round(v,2)for k,v in out['phase_seconds'].items()}
    return out

if __name__=='__main__':
    import sys
    print(json.dumps(report(Path(sys.argv[1])),indent=1))
