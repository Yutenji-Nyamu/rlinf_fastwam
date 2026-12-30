"""Match the exact 180k unreviewed proposals to the executed prefixes. No extra simulator."""
from lanes187 import *
from collections import Counter
def code(ch):return np.asarray(ch,dtype=np.float32)
def compare(anchor,frozen):
    rows=[]
    for key,folder in sorted(anchor.items()):
        a=w.read(folder/'result.json')
        t=a['t'];seed=a['seed']
        f=frozen/str(t)/'5'/str(seed)
        r=w.read(f/'result.json')
        assert r['seed']==seed and a['revision']==r['checkpoint'] and r['channel']==5 and r['complete']
        tape=np.load(f/'tape.npz');z=np.load(folder/'executed.npz')
        b=tape['raw'][[h['raw'][0] for h in r['calls']]];c=tape['commands'];d=z['commands']
        x=a['history'];u=a['steps'];v=r['steps']
        assert len(d)==u and len(c)==v
        assert len(x)==a['calls'] and x[0]['start']==0
        first=np.load(folder/'frame-000.npy')
        raw0=bool(np.array_equal(first,b[0]))
        afirst=next((h['start']for i,h in enumerate(x) if h['channel']!=5 or not np.array_equal(d[h['start']:h['start']+160],np.load(folder/f'frame-{i:03d}.npy')[:min(160,u-h['start'])])),None)
        # Count a no-op decision only if every command is equal, with the normal clock.
        auto_a=afirst is None and [h['start']for h in x]==list(range(0,u,160))
        calls=r['calls']
        ffirst=next((h['start']for i,h in enumerate(calls)if h['decision']['gar']['phase']!='proposal' or h['start']!=i*160 or h['end']!=min(v,160*(i+1)) or
              not np.array_equal(c[h['start']:h['end']],b[i][:h['end']-h['start']])),None)
        auto_f=ffirst is None and len(calls)==(v+159)//160 and len(calls)==len(b)
        def delta(arr1,arr2):
            n=min(len(arr1),len(arr2))
            p=np.where(np.any(arr1[:n]!=arr2[:n],axis=tuple(range(1,arr1.ndim))))[0]
            return int(p[0]) if len(p)else None
        # Only aggregate physical observations, never publish review text.
        wd=delta(z['world'],tape['world'])
        roles=sorted({goal['role'] for ev in r['events'] for goal in ev['request']['gar']['goals']})
        lift=lambda world:np.round(1000.*(world[:,:,2].max(0)-world[0,:,2]).astype(float),1).tolist()
        pred=lambda h:h['commit']['status']
        row=dict(task=t,seed=seed,agent=int(a['success']),rules=int(r['success']),same_first=raw0,
            same_noise=bool(x[0]['noise']==calls[0]['decision']['noise_seed']),agent_autonomous=auto_a,rules_autonomous=auto_f,
            agent_targets0=len(x[0]['answer']['edits']),first_targets=sorted(set(e['target']for e in x[0]['answer']['edits'])),commands_first_diff=delta(d,c),world_first_diff=wd,first_agent_edit=afirst,first_rules_change=ffirst,
            agent_steps=u,rule_steps=v,agent_calls=a['calls'],first_decision=pred(x[0]),roles=roles,
            rejected=sum(len(h['commit']['rejected'])for h in x),agent_lift_mm=lift(z['world']),rule_lift_mm=lift(tape['world']))
        rows.append(row)
        z.close();tape.close()
    assert len(rows)==240
    def stats(arr):
        return {k:sum(int(test(i))for i in arr) for k,test in dict(n=lambda i:1,rule=lambda i:i['rules'],agent=lambda i:i['agent'],
            rules_only=lambda i:i['rules'] and not i['agent'],agent_only=lambda i:i['agent'] and not i['rules'],both_fail=lambda i:not(i['rules']or i['agent']),
            same_start=lambda i:i['same_first']and i['same_noise'],rule_plain=lambda i:i['rules_autonomous'],agent_plain=lambda i:i['agent_autonomous'],
            rules_only_plain=lambda i:i['rules'] and not i['agent']and i['rules_autonomous']and i['same_first'],
            agent_only_plain=lambda i:i['agent'] and not i['rules']and i['rules_autonomous']and i['same_first'],
            rules_only_missed=lambda i:i['rules']and not i['agent'] and i['agent_autonomous']and i['same_first'],
            both_plain=lambda i:i['rules_autonomous']and i['agent_autonomous'],
            plain_disagree=lambda i:i['rules_autonomous']and i['agent_autonomous']and i['agent']!=i['rules']).items()}
    return dict(source='182-180k onepass and reactive',all=stats(rows),by_task=[stats([i for i in rows if i['task']==t]) for t in range(5)],rows=rows)
if __name__=='__main__':
    out=compare(select()[0],H/'joint/scores/180000')
    w.save(R/'paired180.json',out)
    print(out['all'])
