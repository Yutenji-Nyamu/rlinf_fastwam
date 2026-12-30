"""Pair old panels by task, seed, revision. Quantities are per completed episode."""
from pathlib import Path
import json,collections,sys
R=Path(__file__).resolve().parent
M=R.parent;H=M.parent/'handoff182'
A=H/'astra187';V=A/'v2'
read=lambda f:json.loads(f.read_bytes())
def used(eps):
    calls=[c['answer']for r in eps for c in r['history']]
    keys=['input_tokens','cached_input_tokens','output_tokens']
    raw={k:sum(r['usage'][k]for r in calls)for k in keys}
    raw.update(calls=len(calls),total=raw['input_tokens']+raw['output_tokens'],seconds=round(sum(c['seconds']for c in calls),1))
    return dict(n=len(eps),success=sum(int(r['success'])for r in eps),tokens_inclusive=True,tally=raw,each={k:round(v/len(eps),2)for k,v in raw.items()})
def compare():
    rows=[];pilot=[]
    official=read(M/'five182/halfseeds182.json')
    bank=read(A/'bank.json')
    panel=read(H/'mid182/panel.json')
    checkpoint=read(H/'joint/scores/180000/model.json')['sha256']
    arb=read(V/'canonical187.json')
    for t,task in enumerate(official):
        case=panel[task['task']]
        seeds=set(task['seeds'])
        assert {a['seed']for a in bank if a['policy']=='pi'and a['t']==t and a['ckpt']==checkpoint}==seeds and len(seeds)==48
        assert set(map(int,case['autonomous']))==seeds
        for seed in task['seeds']:
            key=f'{t}-{seed}-pi'
            found=[read(a/key/'result.json')for a in [V/'live',V/'matched187',V/'ahead187'] if (a/key/'result.json').is_file()and read(a/key/'result.json').get('protocol')=='onepass187']
            assert len(found)==1 and found[0]['revision']==checkpoint and found[0]['seed']==seed and found[0]['t']==t
            pilot.append(found[0])
            auto=read(H/f'mid182/autonomous/100000/{t}/5/{seed}/result.json')
            fun=read(H/f'joint/scores/180000/{t}/5/{seed}/result.json')
            assert auto['seed']==fun['seed']==seed and auto['success']==case['autonomous'][str(seed)]['success'] and fun['checkpoint']==checkpoint
            assert auto['scenes']==fun['scenes']==task['sha256'] and auto['complete'] and fun['complete']
            rows.append([t,seed]+[int(case[k][str(seed)]['success'])for k in ['native','autonomous','reactive']]+[int(fun['success']),int(found[0]['success'])])
    names=['task','seed','pi_rt2','pi182_auto_100k','pi182_functions_100k','pi182_functions_180k','pi182_astra_180k']
    sums=[[sum(r[i] for r in rows if r[0]==t or t==5)for i in range(2,7)] for t in range(6)]
    paired=[dict(n=sum(r[-2]==i and r[-1]==j for r in rows),functions=i,astra=j)for i in (0,1)for j in (0,1)]
    assert len(pilot)==240
    return dict(names=names,rows=rows,by_task_then_total=sums,paired=paired,cost=used(pilot))
if __name__=='__main__':print(json.dumps(compare()))