"""Count the most recent usage per project SDK session started in a time window."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

BASE = Path('/data/chenyiteng/deployment-20261202/visual-steering56')
RATES = {'gpt-6-luna':(2.5, .25, 12.5), 'gpt-6.1-terra':(25, 1.25, 125), 'gpt-6.1-sol':(50, 2.5, 250)}
SIGNALS = [('recovery','write one executable recovery/continuation candidate'),
           ('failure_selection','inspect this real failed agent+vla episode'),
           ('point_review','review visual-language point labels'),
           ('annotation','annotate this real robot demonstration'),
           ('online','run the actual task to completion using the existing pi0.5'),
           ('online','run_monitored_policy'), ('online','register_monitor')]


def role_for(head):
    # The first task message precedes image bytes in RPent's message.
    for line in head.splitlines():
        if b'"response_item"' not in line or not re.search(rb'"role"\s*:\s*"user"', line):
            continue
        low = line.lower()
        for role, signal in SIGNALS:
            if signal.encode() in low:
                return role
    return None


def metadata_and_usage(path):
    size = path.stat().st_size
    with path.open('rb') as stream:
        first = stream.read(256*1024)
        if size > len(first):
            stream.seek(max(len(first),size-256*1024))
        tail = stream.read()
    meta, ctx, usage = {}, {}, {}
    for line in (first+b'\n'+tail).splitlines():
        if not any(x in line for x in (b'"session_meta"',b'"turn_context"',b'"token_count"')):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        payload = event.get('payload',{})
        if event.get('type') == 'session_meta':
            meta = payload
        elif event.get('type') == 'turn_context':
            ctx = payload
        elif payload.get('type') == 'token_count':
            candidate = (payload.get('info') or {}).get('total_token_usage') or {}
            if candidate.get('total_tokens',0) >= usage.get('total_tokens',0):
                usage = candidate
    return meta, ctx, usage, role_for(first)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--hours',type=float,default=2)
    args = p.parse_args()
    end = time.time()
    start = end - args.hours*3600
    root = Path(json.loads((BASE/'inference-environment.json').read_text())['CODEX_HOME'])/'sessions'
    seen = set()
    roles = defaultdict(Counter)
    model_rows = defaultdict(Counter)
    for path in root.rglob('*.jsonl'):
        if path.stat().st_mtime < start:
            continue
        meta, ctx, usage, role = metadata_and_usage(path)
        if not meta.get('timestamp') or meta.get('id') in seen:
            continue
        stamp = datetime.fromisoformat(meta['timestamp'].replace('Z','+00:00')).timestamp()
        if not start <= stamp <= end:
            continue
        seen.add(meta['id'])
        role = role or 'unclassified'
        model = ctx.get('model') or 'unknown'
        in_tokens = usage.get('input_tokens',0)
        cached = usage.get('cached_input_tokens',0)
        output = usage.get('output_tokens',0)
        counts = Counter(sessions=1,with_usage=bool(usage),input=in_tokens,cached=cached,output=output,
                         reasoning=usage.get('reasoning_output_tokens',0))
        if model in RATES:
            std_in,std_cache,std_out = RATES[model]
            counts['standard_rate_credit_equivalent'] = ((in_tokens-cached)*std_in+cached*std_cache+output*std_out)/1e6
        roles[role].update(counts)
        model_rows[f'{role}/{model}/{ctx.get("effort") or "unknown"}'].update(counts)
    for group in (roles,model_rows):
        for v in group.values():
            if 'standard_rate_credit_equivalent' in v:
                v['standard_rate_credit_equivalent']=round(v['standard_rate_credit_equivalent'],3)
    print(json.dumps(dict(window_start=datetime.fromtimestamp(start,timezone.utc).isoformat(),
                          window_end=datetime.fromtimestamp(end,timezone.utc).isoformat(),by_role=roles,
                          by_role_model_effort=model_rows,
                          units='Distinct sessions by start time; last logged cumulative counts. Standard-rate estimate, not billed credits.')))


if __name__ == '__main__':
    main()
