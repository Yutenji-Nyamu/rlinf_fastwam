"""Build a local, single-file audit of the five fixed 192-scene cohorts and their training provenance."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parent
def read(file):return json.loads((ROOT/file).read_bytes())
def build(scores=None,complete=False):
    banks=read('banks182.json')
    pools=read('splits182.json')
    sampler=read('coverage182.json')['sampling']
    draws=sampler['by_task']
    examples=read('actual182.json')['report']
    tasks=[]
    selected=['expert','recovery','fast','careful','lift_high','follow']
    totals=0
    for i,(bank,pool,r)in enumerate(zip(banks,pools,draws)):
        assert bank['task']==pool['task']==r['name']
        episodes=[50,106,34,34,34,346] if not i else [50]+[examples[i-1]['roles'][key]for key in selected[1:]]
        assert sum(episodes)==pool['episodes']
        entries=[]
        for (id,src,layout),entry in zip(bank['ordered'],pool['items']):
            assert id==entry['seed'] and (id in bank['origin'])==(entry['mark']=='expert')
            evidence=[entry['episodes'].get(k,0)for k in selected]
            entries.append([id,src,layout[:12],evidence])
        assert len(entries)==192
        hist=r['by_k']
        assert r['n']==sum(hist)==sum(r['by_role'].values())==sampler['n']//len(draws)
        tasks.append(dict(name=bank['task'],rows=entries,counts=pool['counts'],episodes=episodes,
             samples=[r['by_role'][k]for k in ['normal']+selected[1:]],unique=bank['distinct_text'],n=bank['count'],
             hist=hist,valid=round(r['valid_mean'],1),filtered=bank['reasons'],minimum=bank['enumerate_from']))
        totals+=pool['counts']['new']
    assert len(tasks)==5 and totals==696 and sum(sum(t['episodes'])for t in tasks)==2713
    source=read('warm182.json')
    info=dict(tasks=tasks,batch=sampler['batch'],paired=len(source['pairs']),extra=bool(complete),scores=scores or [])
    return (ROOT/'cohorts182.html').read_text('utf8').replace('__GAR_DATA__',json.dumps(info,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
    dest=Path(sys.argv[1]);dest.parent.mkdir(exist_ok=True,parents=True)
    scores=json.loads(Path(sys.argv[2]).read_bytes())if len(sys.argv)>2 and sys.argv[2]!='-'else []
    dest.with_suffix('.pending').write_text(build(scores,len(sys.argv)>3),'utf8')
    dest.with_suffix('.pending').replace(dest)
