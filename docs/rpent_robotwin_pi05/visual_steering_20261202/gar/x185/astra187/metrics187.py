"""Summarize true live V2 receipts only. Separate rejections, unexecuted drafts and terminal outcomes."""
from pathlib import Path
from collections import Counter,defaultdict
import json,time,sys
import numpy as np
here=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_bytes())
def summary():
    root=here/'v2'
    bank=read(here/'bank.json')
    receipts=[];paired=defaultdict(dict);totals=defaultdict(Counter);counts=defaultdict(Counter)
    checked=set()
    for meta in bank:
        t,seed,side=meta['t'],meta['seed'],meta['policy']
        key=f'{t}-{seed}-{side}';folder=root/'live'/key
        if not (folder/'trace.json').exists():continue
        done=(folder/'result.json').exists()
        branch=read(folder/'result.json') if done else {}
        records=branch.get('history') or read(folder/'trace.json')
        base=(here.parent/'joint/scores/180000' if side=='pi'else here.parent/'poolplus186/full/x186/eval/step-050000/scores/autonomous')
        base_rec=read(base/f'{t}/5/{seed}/result.json')
        same_order=meta['complete'] and base_rec['checkpoint']==meta['ckpt']
        baseline=base_rec['success'] if same_order else None
        first=records[0]['answer']
        counts[side]['started']+=1
        counts[side]['first_'+first['decision']]+=1
        applied=0;issues=[];edits=0;style=Counter();style_asked=Counter();types=Counter();net=seconds=0.;accepted=0
        for j,h in enumerate(records):
            a=h['answer'];seconds+=a['seconds'];net+=h['latency']
            checked.add(h['input'])
            if h['version']>1:
                doc=read(folder/f'frame-{j:03d}.json')
                if doc['issue']:issues.append(doc['issue'])
                elif h['goals'] or records[j-1]['channel']!=h['channel']:applied+=1
            if a['decision']=='edit':
                edits+=1;types.update(edit['target']for edit in a['edits'])
                if a['style']!='keep':style_asked[a['style']]+=1
            else:accepted+=1;style[h['channel']]+=1
        item=dict(key=key,inputs=[r['input'] for r in records],first=first['decision'],calls=len(records),seconds=round(seconds,3),net_seconds=round(net,3),
                edits=edits,requested_fields=types,style_requests=style_asked,applied=applied,
                accepted=accepted,accepted_styles=style,issues=issues,status='awaiting_physics_or_decision',
                baseline=baseline,success=None,stable=None)
        if done:
            assert branch['revision']==meta['ckpt'] and branch['state']=='official'
            item.update(success=branch['success'],stable=branch['stable'],steps=branch['steps'],wall=branch['wall'])
            status='baseline_has_privileged_intervention' if baseline==None else {
                (True,True):'kept_success',(False,True):'false_to_true',
                (True,False):'true_to_false',(False,False):'kept_failure'}[baseline,branch['success']]
            item['status']=status
            paired[(t,seed)][side]=branch['success']
            for stats in (totals[side],totals[side+'-'+str(t)]):
                stats.update({'complete':1,'success':int(branch['success']),'stable':int(branch['stable']),status:1,
                  'decisions':len(records),'edited_cases':int(edits>0),'accepted_without_edits':int(edits==0),'invalid_edits':len(issues)})
        counts[side].update({'calls':len(records),'accept':accepted,'requests':edits,'applied':applied,'invalid':len(issues)})
        receipts.append(item)
    queued=[p for p in (root/'spool').glob('*.answer')if p.name.split('.')[1]not in checked]
    output=dict(server=time.strftime('%Y-%m-%d %H:%M:%S'),counts=dict(counts),totals=dict(totals),
             fully_paired=sum(len(v)==2 for v in paired.values()),staged_not_live=len(queued),receipts=receipts)
    return output
if __name__=='__main__':
    r=summary()
    if '--full'not in sys.argv:r.pop('receipts')
    print(json.dumps(r,indent=2,ensure_ascii=False))
