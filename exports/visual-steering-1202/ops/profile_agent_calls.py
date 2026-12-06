"""Count external API events in a reproducible project sample without saving image or message content."""
import argparse,hashlib,json,random,re,time
from collections import Counter
from pathlib import Path
from usage_by_role import BASE, metadata_and_usage

def profile(paths):
    counts=Counter(); calls=Counter(); image_events=Counter()
    for path in paths:
        seen=set()
        with path.open('rb') as file:
            for line in file:
                if b'"response_item"' not in line or not any(key in line for key in (b'function_call',b'custom_tool_call')):continue
                try:item=json.loads(line)['payload']
                except (ValueError,KeyError):continue
                kind=item.get('type','')
                if kind in ('function_call','custom_tool_call'):
                    text=str(item.get('arguments') or item.get('input') or '')
                    name=item.get('name','unknown').split('.')[-1]
                    calls[name]+=1
                    for word in ('run_monitored_policy','register_monitor','get_observation','get_state','observe','status'):
                        if re.search(r'\b'+word+r'\b',text):counts['mentions_'+word]+=1
                elif kind in ('function_call_output','custom_tool_call_output'):
                    out=item.get('output');counts['output_events']+=1
                    if isinstance(out,str):
                        if 'still running' in out.lower() or 'cell id' in out.lower():counts['running_messages']+=1
                        continue
                    if not isinstance(out,list):continue
                    for block in out:
                        if not isinstance(block,dict):continue
                        val=block.get('image_url','')
                        if isinstance(val,dict):val=val.get('url','')
                        if not isinstance(val,str) or not val.startswith('data:image/'):continue
                        digest=hashlib.sha256(val.encode('ascii')).digest()
                        image_events['total']+=1
                        if digest in seen:image_events['identical_in_same_session']+=1
                        seen.add(digest)
    return dict(sessions=len(paths),calls=dict(calls),events=dict(counts),image_blocks=dict(image_events))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--role',default='online')
    parser.add_argument('--hours',type=float,default=13)
    parser.add_argument('--samples',type=int,default=24)
    args=parser.parse_args()
    root=Path(json.loads((BASE/'inference-environment.json').read_bytes())['CODEX_HOME'])/'sessions'
    cut=time.time()-args.hours*3600
    recent=sorted(p for p in root.rglob('*.jsonl') if p.stat().st_mtime>=cut)
    random.Random(20261206).shuffle(recent);chosen=[]
    for p in recent:
        _,_,u,role=metadata_and_usage(p)
        if role==args.role and u:chosen.append(p)
        if len(chosen)==args.samples:break
    print(json.dumps(dict(role=args.role,**profile(chosen))))
