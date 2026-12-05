"""Report the native outcomes and logged SDK usage of the prespecified collection trial."""
from collections import Counter
import json
from pathlib import Path
import time
from usage_by_role import metadata_and_usage, RATES

BASE=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
ROOT=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-rollouts')


def read(path):
    return json.loads(path.read_text())


def main():
    trial=read(BASE/'inference/online_effort_trial.json')
    home=Path(read(BASE/'inference-environment.json')['CODEX_HOME'])/'sessions'
    rows=[]
    for effort, seeds in [('low',trial['low_seeds']),('medium',trial['regular_seeds'])]:
        for seed in seeds:
            run=ROOT/trial['task']/f'seed-{seed}'
            config=run/'online-model.json'
            row=dict(seed=seed,effort=effort,status='queued')
            rows.append(row)
            if not config.exists():
                continue
            selected=read(config)
            assert selected['effort']==effort and selected['model']=='gpt-6.1-terra'
            row['status']='running'
            if (run/'done.json').exists():
                done=read(run/'done.json')
                row.update(status=done['status'],actions=done.get('policy_actions'))
            elif (run/'initialization_rejected.json').exists() and (run/'initialization_rejected.json').stat().st_mtime>=config.stat().st_mtime:
                row['status']='initialization_rejected'
            outcome=run/'policy/collection.json'
            if outcome.exists():
                recorded=read(outcome)
                row.update(native_success=recorded['policy_status'].get('eval_success'),vla_calls=recorded.get('tool_calls'))
            stream=next((run/'policy').glob('*.stream.jsonl'),None)
            if not stream:continue
            with stream.open('rb') as f:
                line=f.readline()
                if not line.strip():continue
                tid=(json.loads(line).get('payload') or {}).get('thread_id')
            if not tid:continue
            session=next(home.glob(f'*/*/*/*{tid}.jsonl'),None)
            if session is None:continue
            _,ctx,usage,_=metadata_and_usage(session)
            if not usage:continue
            if ctx.get('model')!=selected['model'] or ctx.get('effort')!=effort:
                row['session_mismatch']=True
                continue
            fields=('input_tokens','cached_input_tokens','output_tokens','reasoning_output_tokens')
            row['usage']={k:usage.get(k,0) for k in fields}
            inc,cached,out=RATES[selected['model']]
            row['standard_rate_credit_equivalent']=round(((usage['input_tokens']-usage['cached_input_tokens'])*inc+
                usage['cached_input_tokens']*cached+usage['output_tokens']*out)/1e6,4)
    groups={}
    for effort in ('low','medium'):
        ended=[r for r in rows if r['effort']==effort and r['status'] in ('natural_success','natural_failure')]
        measured=[r for r in ended if 'standard_rate_credit_equivalent' in r]
        successes=sum(r['status']=='natural_success' for r in ended)
        credits=sum(r['standard_rate_credit_equivalent'] for r in measured)
        groups[effort]=dict(finished=len(ended),successes=successes,sessions_with_usage=len(measured),
            standard_credit_equivalent=round(credits,3),credits_per_success=(
                round(credits/successes,3) if successes and len(measured)==len(ended) else None))
    print(json.dumps(dict(time=time.time(),local_time=time.strftime('%Y-%m-%d %H:%M:%S'),
          task=trial['task'],rows=rows,groups=groups,statuses=dict(Counter(r['status'] for r in rows)))))


if __name__=='__main__':main()
