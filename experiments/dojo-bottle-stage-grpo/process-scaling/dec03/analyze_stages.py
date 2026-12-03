"""Join native episodes to completed rounds; reuse the accepted stage-credit analysis."""
import argparse, json, sys
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'dec02'))
from interpret_stages import brief, paired, compare

private = root / 'exports/visual-steering-1202/private'
parser=argparse.ArgumentParser()
parser.add_argument('--native',type=Path,default=private/'grpo-stages-live-final-1203.out')
parser.add_argument('--training',type=Path,default=private/'grpo-curves-final-1203.out')
parser.add_argument('--output',type=Path,default=Path(__file__).parent/'stage-analysis.json')
args=parser.parse_args()
native = json.loads(args.native.read_text(encoding='utf-8'))
obs = json.loads(args.training.read_text(encoding='utf-8'))

ev = {int(k): v for k,v in native['eval'].items()}
tr = {g:{round(t,2):r for t,r in v} for g,v in native['train'].items()}
rounds = []
for a in obs['rounds']:
    groups = []
    for wave in a['waves']:
        for gpu,pair in zip(['5','6'],wave):
            rows = tr[gpu].get(round(pair[1],2), [])
            groups.extend(rows[i:i+8] for i in range(0,len(rows),8))
    if sum(map(len,groups)) == 256 and sum(r[1] for group in groups for r in group) == a['won']:
        rounds.append((a['round'],groups))
out = {'eval':{k:brief(v) for k,v in ev.items()},
       'paired_0_to_140':paired(ev[0],ev[140]), 'paired_70_to_140':paired(ev[70],ev[140]),
       'matched_rounds':len(rounds), 'missing_native_rounds':[6,7]}
for name,selected in [('early11_20',[(i,g) for i,g in rounds if 11<=i<=20]),
                      ('late138_147',[(i,g) for i,g in rounds if 138<=i<=147]),('all',rounds)]:
    groups = [g for _,gs in selected for g in gs]; rows = [r for g in groups for r in g]
    ids = {i for i,_ in selected}
    metrics = [r['tb'] for r in obs['rounds'] if r['round'] in ids]
    tags = ['train/actor/grad_norm','train/actor/approx_kl','train/actor/clip_fraction',
            'rollout/advantages_mean','time/actor_training','time/generate_rollouts','time/step']
    out[name] = {'rounds':sorted(ids),'episodes':len(rows),'summary':brief(rows),'stage_credit':compare(groups),
                 'metrics':{tag:mean(r[tag] for r in metrics if tag in r) for tag in tags}}
recent = [r['tb'] for r in obs['rounds'] if r['round']>120 and r['round']%10!=0 and 'time/step' in r['tb']]
out['recent_timing'] = {tag:{'mean':mean(r[tag] for r in recent),'median':median(r[tag] for r in recent)}
                        for tag in ['time/actor_training','time/generate_rollouts','time/step']}
out['method'] = {'rows':'[layout_id,success,actions,bottles,first1,first2,first3,first4]',
 'join':'Completed-round per-card wave timestamps; require exactly 256 episodes and matching native wins.',
 'credit':'Native-event reconstruction from dec02/interpret_stages.py; absolute advantage sum is not a gradient norm.',
 'layout':'Training layout id alone does not distinguish the two source pools; no unique-layout claim here.'}
args.output.write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps({k:out[k] for k in ['matched_rounds','paired_0_to_140','paired_70_to_140','recent_timing']}))
