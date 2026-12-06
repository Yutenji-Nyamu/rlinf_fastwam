"""Align study sessions to a single observed weekly account window without reading chats."""
import json,time
from datetime import datetime
from collections import defaultdict
from pathlib import Path
from usage_by_role import BASE,RATES,metadata_and_usage
def stamp(s):return datetime.fromisoformat(s.replace('Z','+00:00')).timestamp()
def main():
    end=time.time();begin=end-15*3600
    home=Path(json.loads((BASE/'inference-environment.json').read_bytes())['CODEX_HOME'])/'sessions'
    rows=[];meter=defaultdict(list)
    for p in home.rglob('*.jsonl'):
        if p.stat().st_mtime<begin:continue
        m,c,u,role=metadata_and_usage(p);reg=RATES.get(c.get('model'))
        if not u or not role or not reg or not m.get('timestamp'):continue
        with p.open('rb') as file:
            file.seek(max(0,p.stat().st_size-65536))
            for ln in reversed(file.read().splitlines()):
                if b'"rate_limits"' not in ln:continue
                try:
                    e=json.loads(ln);limit=e['payload'].get('rate_limits') or {}
                    w=next((limit[k] for k in ('secondary','primary') if (limit.get(k) or {}).get('window_minutes')==10080),{})
                except (KeyError,ValueError):continue
                if not w or limit.get('limit_id') not in (None,'codex'):continue
                finish=stamp(e['timestamp']);start=stamp(m['timestamp'])
                # The displayed reset can move a few seconds with an updated request.
                # A genuine allowance reset is visible as a drop in the billed percentage.
                reset='account_weekly'
                if not begin<=finish<=end:break
                meter[reset].append((finish,w['used_percent']))
                i=u.get('input_tokens',0);cache=u.get('cached_input_tokens',0);out=u.get('output_tokens',0)
                rows.append((start,finish,reset,role,((i-cache)*reg[0]+cache*reg[1]+out*reg[2])/1e6))
                break
    reports=[]
    for reset,m in meter.items():
        m.sort()
        drops=[b[0] for a,b in zip(m,m[1:]) if b[1]<a[1]-3]
        if drops:m=[a for a in m if a[0]>=drops[-1]]
        t0,v0=m[0];t1,v1=m[-1]
        by_role=defaultdict(float)
        for a,b,k,r,cost in rows:
            if k==reset and t0<=a<=b<=t1:by_role[r]+=cost
        reports.append(dict(start=t0,end=t1,first_pct=v0,last_pct=v1,observations=len(m),roles={r:round(c,2) for r,c in by_role.items()},credits_per_observed_percentage_point=round(sum(by_role.values())/(v1-v0),2) if v1>v0 else None))
    print(json.dumps(sorted(reports,key=lambda x:x['end'])))
if __name__=='__main__':main()
