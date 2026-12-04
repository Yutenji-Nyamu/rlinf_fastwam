"""Reconstruct paired fixed-layout and stage-credit results from native receipts."""
import json,statistics,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'exports/dojo-stage-grpo-1129/dec02'))
from interpret_stages import brief,paired,compare
p=root/'exports/visual-steering-1202';native=json.loads((p/'public/grpo-native-stages-1204.json').read_text(encoding='utf8'))
curves=json.loads((p/'public/grpo-training-records-1204.json').read_text(encoding='utf8'))
ev={int(k):v for k,v in native['eval'].items()};tr={g:{round(t,2):r for t,r in rows} for g,rows in native['train'].items()}
rounds=[]
for r in curves['rounds']:
 groups=[]
 for wave in r['waves']:
  for gpu,pair in zip(['5','6'],wave):
   rows=tr[gpu].get(round(pair[1],2),[]);groups.extend(rows[i:i+8] for i in range(0,len(rows),8))
 if sum(map(len,groups))==256 and sum(v[1] for g in groups for v in g)==r['won']:rounds.append((r,groups))
out={'evaluations':{n:{**brief(rows),**paired(ev[0],rows)} for n,rows in ev.items()},
     'paired10to40':paired(ev[10],ev[40]),'paired_layouts0to40':[{'layout':a[0],'initial':a,'cp40':b} for a,b in zip(ev[0],ev[40])],
     'matched_rounds':len(rounds),'windows':{}}
for name,lo,hi in [('early',1,10),('late',38,47),('all',1,47)]:
 selected=[(r,g) for r,g in rounds if lo<=r['round']<=hi];groups=[g for r,gg in selected for g in gg]
 metrics=[r['tb'] for r,g in selected];credit=compare(groups)
 out['windows'][name]={'rounds':[r['round'] for r,g in selected],'summary':brief([r for g in groups for r in g]),'credit':credit,
  'metrics':{k:statistics.mean(m[k] for m in metrics if k in m) for k in ['train/actor/approx_kl','train/actor/grad_norm','train/actor/clip_fraction']},
  'time_credit_fraction':sum(r['sum_abs_time'] for r in credit)/(sum(r['sum_abs_stage']+r['sum_abs_time'] for r in credit)),
  'reversed_time_order_fraction':sum(r['reversed'] for r in credit)/sum(r['comparable_pairs'] for r in credit)}
(p/'public/grpo-diagnosis-1204.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(out,ensure_ascii=False))
