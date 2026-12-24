"""Recount closed-loop scheduling, recorded decisions and network width from the official evaluation trees."""
from pathlib import Path
import json,collections,time
def read(f):return json.loads(f.read_bytes())
def recount(g):
    s=g/'style-selection152'
    tables={}
    for group,base in [('extension',s/'extension154'),('A',g/'one-selection149a'),('careful',s/'careful155')]:
        for rt in sorted(base.glob('runtime-*')):
            step=rt.name.split('-')[-1].split('_')[-1]
            cfg=read(rt/'plan.json')
            assert [len(row) for row in cfg['lanes']]==[8]*24
            taken=[r for side in (0,1)for r in read(rt/('pending155-%s.json'%side))['taken']]
            assert len(taken)==len(set(r[2]for r in taken))==192
            assert all(owner%2==src%2 and [seed]in cfg['lanes'][src] for owner,src,seed in taken)
            t=collections.Counter(groups=0,episodes=0,workers=len(cfg['lanes']),transfers=sum(a!=b for a,b,c in taken))
            routes=collections.Counter()
            events=set()
            for f in base.glob('rollouts/*-'+step+'-*/formal/A/verified.json'):
                report=read(f)
                t.update(groups=1,episodes=report['n'],success=report['success'])
                for b in f.parent.glob('batches-g*.jsonl'):
                    for line in b.read_text().splitlines():
                        d=json.loads(line)
                        ident=(b.name,d['time'],d['batch_id'])
                        if ident in events:continue
                        events.add(ident)
                        audits=[r.get('gar_audit',{})for r in d['requests']]
                        t['unique_batches']+=1
                        if any(r.get('shadow4')for r in audits):
                            t['paired_check']+=1
                            t['check_diff']+=int(any(r.get('width_match')is False for r in audits))
                        elif any(r.get('network_rows')==4 for r in audits):t['direct4']+=1
                        elif any(r.get('network_rows')==16 for r in audits):t['only16']+=1
                        else:t['not_labeled']+=1
                for rec in f.parent.glob('seed-*/reaction.jsonl'):
                    for text in rec.read_text().splitlines():
                        d=json.loads(text)
                        t['decisions']+=1
                        for item in d.get('attempts',[]):
                            if isinstance(item,dict):t['skipped_physics']+=int(item.get('skipped_physics')==True)
                        routes[str(d.get('outcome'))]+=1
            assert t['episodes']==192*t['groups'] and t['groups']>0
            ctl=read(rt/'verified.json')
            tables[group+'-'+step]=dict(t,decision_types=dict(routes),seconds={k:round(ctl[k],3)for k in ('load_s','rollout_s','total_s')})
    assert sum(x['episodes']for x in tables.values())==7872
    return tables
if __name__=='__main__':
    here=Path(__file__).resolve().parent
    tables=recount(here.parent)
    (here/'perf163.json').write_text(json.dumps(tables,indent=2)+'\n')
    print('audited',len(tables))
