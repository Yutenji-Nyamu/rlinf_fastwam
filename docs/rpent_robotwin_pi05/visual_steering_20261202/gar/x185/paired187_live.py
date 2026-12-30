"""Compute the main scorecard only on finished matched scenes; do not count preview-only receipts."""
import json, statistics, sys
from pathlib import Path
from collections import Counter
def read(p):
    return json.loads(p.read_bytes())
def row(root,side,t,seed,ref,known):
    folder=root/'live'/f'{t}-{seed}-{side}'
    final=folder/'result.json'
    if not final.is_file():
        return
    z=read(final)
    assert (z['t'],z['seed'],z['policy'],z['revision'],z['state'])==(t,seed,side,ref['ckpt'],'official')
    log=z['history']
    assert len(log)==z['calls'] and log[-1]['answer']['decision']=='accept'
    decisions=[h['answer']['decision'] for h in log]
    assert decisions.count('accept')==z['windows']
    asked=[(h['start']+p['slot'],p)for h in log for p in h['answer']['edits']]
    applied=[]
    for h,j in zip(log,log[1:]):
        if j['answer']['decision']=='accept'and j['start']==h['start'] and j['goals']:
            applied.extend(h['start']+p['slot'] for p in h['answer']['edits'])
    cached=sum(h['answer']['seconds']for h in log if h['cached'])
    row=dict(t=t,seed=seed,side=side,outside_x186=known,ok=z['success'],stable=z['success'] and z['stable'],
        steps=z['steps'],decisions=z['calls'],drafts=len(log),committed=z['windows'],edits=decisions.count('edit'),
        max_revisions=max(h['version']for h in log)-1,targets=len(asked),accepted_targets=len(applied),
        accepted_in_horizon=sum(k<=z['steps']for k in applied),styles=[h['channel']for h in log if h['answer']['decision']=='accept'],
        wall_s=round(z['wall'],3),review_s=round(sum(h['answer']['seconds']for h in log),3),cached_review_s=round(cached,3),
        gar_s=round(sum(h['latency']for h in log),3))
    return row
def calc(here):
    panel=read(here/'bank.json')
    known={(t,z['seed']):z['outside_pool']for t in range(5)for z in read(here.parent/f'poolplus186/full/x186/eval/step-050000/scores/core-{t}.json')['rows']}
    assert len(known)==240 and len(panel)==480
    pair={k:{} for k in known}
    for r in panel:
        t,s,side=r['t'],r['seed'],r['policy']
        k=t,s
        d=row(here/'v2',side,t,s,r,known[k])
        if d:pair[k][side]=d
    done=[p for p in pair.values() if len(p)==2]
    def report(samples):
        def one(rows):
            if not rows:return {'n':0}
            return dict(n=len(rows),success=sum(r['ok']for r in rows),stable=sum(r['stable']for r in rows),
                        edited=sum(r['edits']>0 for r in rows),accepted_targets=sum(r['accepted_targets']for r in rows),
                        accepted_in_horizon=sum(r['accepted_in_horizon']for r in rows),
                        median={f:round(statistics.median(r[f]for r in rows),3)for f in ('decisions','committed','edits','review_s','wall_s','cached_review_s')})
        rec={s:one([p[s] for p in samples]) for s in ('pi','x')}
        rec.update(joint_outcomes=dict(Counter(('pi_pass' if p['pi']['ok'] else 'pi_fail')+'_'+('x_pass' if p['x']['ok'] else 'x_fail')for p in samples)))
        return rec
    return dict(completed={side:sum(side in p for p in pair.values()) for side in ('pi','x')},
        both=len(done),paired=report(done),outside_x186=report([p for p in done if p['x']['outside_x186']]),
        tasks=[report([p for p in done if p['pi']['t']==t])for t in range(5)],matched=done)
if __name__=='__main__':
    print(json.dumps(calc(Path(sys.argv[1])),ensure_ascii=False))
