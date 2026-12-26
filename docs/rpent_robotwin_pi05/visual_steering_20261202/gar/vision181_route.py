"""Read vision181_cases.csv, compare two observable causes without using outcome as input."""
import csv,json
from pathlib import Path
import statistics
HERE=Path(__file__).resolve().parent

def route(row):
    # Model predicts insufficient opening -> open fully. Wrist suspicion -> regenerate.
    if not int(row['trigger']):return 'direct'
    return 'direct_open' if int(row['late'])else 'guided'

def collect(data):
    tr=[r for r in data if int(r['trigger'])]
    rescue=[r for r in data if int(r['official'])and not int(r['direct'])]
    prior=[r for r in data if r['first_change']]
    out={}
    for label,flag in [('low_open',lambda r:int(r['late'])),
         ('wrist_only',lambda r:not int(r['late'])),('all',lambda r:True)]:
        subset=[r for r in tr if flag(r)]
        modes={}
        for name in ['direct_open','guided','mixed']:
            sel=lambda row:route(row)if name=='mixed'else name
            won=[r for r in subset if int(r[sel(r)])]
            deltas=[int(r['length'])-int(r[sel(r)+'_steps'])for r in won if int(r['direct'])]
            modes[name]=dict(ok=len(won),stable=sum(int(r[sel(r)+'_stable'])for r in won),
               saved=sum(not int(r['direct'])for r in won),original_saves_reproduced=sum(r in rescue for r in won),
               unresolved_previously_success=sum(int(r['direct'])for r in subset if r not in won),
               earlier=sum(n>0 for n in deltas),later=sum(n<0 for n in deltas),matched=len(deltas),
               median_saved=statistics.median(deltas)if deltas else None)
        out[label]=dict(n=len(subset),direct=sum(int(r['direct'])for r in subset),
                direct_by_chunk=sum(int(r['direct'])and int(r['length'])<=int(r['trigger_t'])+100 for r in subset),
                original_saves=sum(r in rescue for r in subset),
                original_changed=sum(r in prior for r in subset),at_goal=sum(float(r['targeted'])>.8 for r in subset),
                **modes)
    out['mixed_known_success']=sum(int(r[route(r)])for r in data)
    out['rescue_same_time']=sum(r['trigger_t']==r['first_change']for r in rescue)
    out['rescue_later']=sum(bool(r['trigger_t']) and int(r['trigger_t'])>int(r['first_change']) for r in rescue)
    out['rescue_missed']=sum(not r['trigger_t']for r in rescue)
    return out
if __name__=='__main__':
    with (HERE/'vision181_cases.csv').open()as f:data=list(csv.DictReader(f))
    assert len(data)==len({(r['seed'],r['style'])for r in data})==768
    results={style:collect([r for r in data if style=='total' or r['style']==style])
           for style in ['total','normal','fast','careful','lift_high']}
    print(json.dumps(results['total'],indent=2))
    (HERE/'vision181_route.json').write_text(json.dumps(results,indent=1)+'\n')
