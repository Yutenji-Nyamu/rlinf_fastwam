"""Aggregate saved SDK usage once per session, never emit prompts or credentials."""
import collections,json,re,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
home=Path(json.loads((B/'inference-environment.json').read_text())['CODEX_HOME'])
decoder=json.JSONDecoder();rows=[];latest_limits=None;unknown=[]
for p in (home/'sessions').rglob('*.jsonl'):
    size=p.stat().st_size
    with p.open('rb') as f:
        head=f.read(196608)
        if size>393216:f.seek(-196608,2);tail=f.read()
        elif size>196608:tail=f.read()
        else:tail=b''
    text=head.decode(errors='replace');usage=None;ctx={};meta={};prompts=[]
    for line in (head+b'\n'+tail).splitlines():
        if b'"session_meta"' in line or b'"turn_context"' in line or (b'"event_msg"' in line and b'"token_count"' in line):
            try:x=json.loads(line)
            except ValueError:continue
            v=x.get('payload',{})
            if x.get('type')=='session_meta':meta=v
            elif x.get('type')=='turn_context':ctx=v
            elif v.get('type')=='token_count' and v.get('info'):
                u=v['info'].get('total_token_usage',{})
                if u and (usage is None or u.get('total_tokens',0)>=usage.get('total_tokens',0)):usage=u
                if v.get('rate_limits') and (latest_limits is None or x['timestamp']>latest_limits['time']):
                    rate=v['rate_limits'];latest_limits=dict(time=x['timestamp'],primary=rate.get('primary'),secondary=rate.get('secondary'),plan_type=rate.get('plan_type'))
    # Only the leading text in user request records; image payloads are ignored.
    for line in text.splitlines():
        if '"response_item"' not in line or '"role":"user"' not in line.replace(' ',''):continue
        for match in re.finditer(r'"text"\s*:\s*',line):
            try:s,_=decoder.raw_decode(line[match.end():])
            except ValueError:continue
            if isinstance(s,str) and not s.startswith(('<environment_context>','# AGENTS.md','<INSTRUCTIONS>')):prompts.append(s)
    prompt='\n'.join(prompts);low=prompt.lower()
    if 'executable recovery/continuation candidate' in low:kind='recovery_code'
    elif ('failure' in low and ('prefix_steps' in low or 'intervention' in low)) and 'annotat' not in low:kind='failure_selection'
    elif any(k in low for k in ('annotat','visual_semantics_pending','need_more_frames','stage_id')):kind='annotation_review'
    elif any(k in low for k in ('run_monitored_policy','register_monitor','robot manipulation','robotwin')):kind='online_agent'
    else:kind='other'
    if kind=='other' and len(unknown)<8:unknown.append(dict(file=p.name,request_prefix=prompt[:500]))
    rows.append(dict(id=meta.get('id',p.name),day=p.parent.name,date=meta.get('timestamp',p.name[8:18])[:10],
        kind=kind,model=ctx.get('model'),effort=ctx.get('effort'),usage=usage or {},has_usage=usage is not None))
unique={r['id']:r for r in rows};rows=list(unique.values())
def group(key):
    result={}
    for r in rows:
        g=result.setdefault(str(r[key]),collections.Counter());g['sessions']+=1;g['with_usage']+=r['has_usage']
        for k,v in r['usage'].items():
            if isinstance(v,(int,float)):g[k]+=v
    return {k:dict(v) for k,v in result.items()}
out=dict(time=time.time(),local_time=time.strftime('%Y-%m-%d %H:%M:%S %Z'),sessions=len(rows),by_kind=group('kind'),
    by_date=group('date'),by_effort=group('effort'),by_model=group('model'),latest_account_limit=latest_limits,
    source='last cumulative token usage per distinct SDK session; reasoning included in output; incomplete sessions may lack usage')
(B/'results/codex-usage-1205.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
(B/'results/codex-usage-classification-private-1205.json').write_text(json.dumps(unknown,ensure_ascii=False))
print(json.dumps(out,ensure_ascii=False))
