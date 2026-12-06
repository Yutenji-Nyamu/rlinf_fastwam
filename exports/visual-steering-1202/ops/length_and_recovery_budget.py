"""Compare executed actions and compute a conditional outstanding recovery budget."""
import json,statistics,time
from collections import Counter,defaultdict
from pathlib import Path
from usage_by_role import BASE,RATES,metadata_and_usage
DATA=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
R=DATA/'natural-rollouts'
def read(p):return json.loads(p.read_bytes())
def stats(a):
    return {'n':len(a),'mean':round(statistics.mean(a),1),'median':statistics.median(a),'p90':sorted(a)[int(.9*(len(a)-1))]} if a else {}
def compute():
    exp=read(DATA/'releases/robotwin50-expert-visual-v0.1.1/manifest.json')
    expert={t['task']:[e['frames'] for e in t['episodes']] for t in exp['tasks']}
    natural=defaultdict(list);failed=[];rec=[];status=Counter();per_task=defaultdict(Counter);attempts=Counter();defer=0;entries=0;eligible=0
    for p in sorted(R.glob('*/seed-*/done.json')):
        r=read(p); outcome=r['status']; t=r['task'];status[outcome]+=1;per_task[t][outcome]+=1
        if outcome=='natural_success':natural[t].append(r['policy_actions'])
        if outcome in ('natural_failure','recovered'):
            failed.append(r['policy_actions'])
            if (p.parent/'failure-entry.json').exists():
                entries+=1;eligible+=bool(read(p.parent/'failure-entry.json')['recoverable'])
            if r.get('recovery_deferred'):defer+=1
            if not r.get('recovery_deferred') or outcome=='recovered':
                attempts['resolved']+=1
                for i in range(1,4):
                    attempt=p.parent/f'recovery-{i:02d}'
                    if (attempt/'teacher.json').exists():attempts[f'generated_{i}']+=1
            if outcome=='recovered':
                run=Path(r['recovery_run']);rec.append(sum(sum(1 for _ in file.open()) for file in (run/'native_steps').glob('*/steps.jsonl') if file.parent.name in ('prefix_replay','teacher')))
    sroot=Path(read(BASE/'inference-environment.json')['CODEX_HOME'])/'sessions'
    costs=defaultdict(list);limits=[];cut=time.time()-12*3600
    for path in sroot.rglob('*.jsonl'):
        if path.stat().st_mtime<cut:continue
        meta,ctx,u,role=metadata_and_usage(path)
        if not u or role not in ('online','recovery','failure_selection'):continue
        model=ctx.get('model');eff=ctx.get('effort');reg=RATES.get(model)
        if reg:
            i=u.get('input_tokens',0);c=u.get('cached_input_tokens',0);o=u.get('output_tokens',0)
            costs[(role,model,eff)].append(((i-c)*reg[0]+c*reg[1]+o*reg[2])/1e6)
        # Only the account's exposed percentage/time window. Never read login material.
        if len(limits)<100 or len(limits)%10==0:
            with path.open('rb') as f:
                f.seek(max(0,path.stat().st_size-65536))
                for ln in reversed(f.read().splitlines()):
                    if b'"rate_limits"' not in ln:continue
                    try:v=json.loads(ln); q=v['payload']['rate_limits'] or {}
                    except (ValueError,KeyError):continue
                    w=next((q[k] for k in ('secondary','primary') if (q.get(k) or {}).get('window_minutes')==10080),None)
                    if w:limits.append([v.get('timestamp'),w.get('used_percent'),w.get('resets_at'),q.get('limit_id')]);break
    outcome_stats={s:stats([x for xs in m.values() for x in xs]) for s,m in [('expert',expert),('natural_success',natural)]}
    outcome_stats.update(policy_failure=stats(failed),repaired_prefix_plus_repair=stats(rec))
    with_cost={'/'.join(k):dict(sessions=len(v),mean=round(statistics.mean(v),4),median=round(statistics.median(v),4),total=round(sum(v),2)) for k,v in costs.items()}
    return dict(time=time.time(),counts=dict(status),deferred=defer,attempts=dict(attempts),entry_decisions=entries,recoverable_entries=eligible,
      actions=outcome_stats,by_task={t:{'expert':stats(expert[t]),'natural_success':stats(natural[t]),'counts':dict(per_task[t])} for t in expert},
      equal_task_means={k:round(statistics.mean(statistics.mean(m[t]) for t in expert if natural[t]),1) for k,m in [('expert',expert),('natural',natural)]},
      role_costs=with_cost,weekly_windows=sorted(limits)[:1]+sorted(limits)[-1:],weekly_samples=len(limits))
if __name__=='__main__':print(json.dumps(compute()))
