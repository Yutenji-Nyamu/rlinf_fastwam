"""Read-only check of the live capture, controller, input digests, and 79k review cameras."""
import time,hashlib,statistics as st,json,collections,os,re
from pathlib import Path
import numpy as np
from switch155 import M,G,D as EV,B,S,read,write
from plan158 import D,commands,digest
from recovery159 import commands as recovery
from prefix164 import eligible,find
from rates164 import H,metrics
import arm159,recap163,pack159
from identical164 import busy
def timeline():
    start=1798082768.4293258
    rows=read(D/'manifest159.json')
    left=[r for r in rows if not (D/r['key']/'pass.json').is_file()or (D/r['key']/'pass.json').stat().st_mtime>=start]
    assert len(left)==178
    have={r['key']for r in rows if (D/r['key']/'pass.json').is_file()}
    current=busy()
    lanes=[]
    for i,groups in enumerate(recap163.lanes(left,8,4)):
        remaining=collections.Counter()
        for batch in groups:
            pending=[r for r in batch if r['key']not in have]
            active=any(r['key']in current for r in pending)
            if not pending:continue
            if active:
                logs=[G/'handoff162'/(r['key']+'.log')for r in batch]
                logs=[p for p in logs if p.is_file()]
                step=0
                if logs:
                    marks=re.findall(r'\x1b\[92m(\d+) / 700',max(logs,key=lambda p:p.stat().st_mtime).read_text(errors='ignore'))
                    if marks:step=min(int(marks[-1]),pending[0]['n'])
                remaining['active_ticks']+=sum(r['n']for r in pending)-step
                continue
            remaining['new_groups']+=1
            for r in pending:
                tape=(recovery if r['style']=='recovery' else commands)(r)
                n,b=find(r,tape,eligible(r,rows,have))
                remaining['unstarted']+=r['n']
                remaining['reusable']+=max(n-2,0) if n>=10 else 0
        lanes.append(dict(remaining,lane=i,card=5+i%2))
    calc=lambda k:sum(r.get(k,0)for r in lanes)
    return dict(snapshot=time.strftime('%F %T'),episodes=len(have),steps=sum(r['n']for r in rows if r['key']in have),
        active_ticks=calc('active_ticks'),unstarted=calc('unstarted'),reusable=calc('reusable'),lanes=lanes)
def evidence():
    state=read(M/'queue159.json')
    assert arm159.payload()==state['source']
    assert all(digest(M/k)==v for k,v in state['camera_helpers164'].items())
    tested=read(H/'tested.json')['tests']
    identical=read(H/'identical.json')['hits']
    live=timeline()
    receipts=[read(H/(k+'.json'))for k,c in tested]
    keys=[r['target']for r in identical]+[k for k,c in tested]
    assert len(set(keys))==len(keys)==22
    for r in read(D/'manifest159.json'):
        if r['key']in keys:pack159.inspect(r)
    tests=[t for a in receipts for t in a['tests']]
    sub=dict(single_med_s=st.median(a['head']for a in tests),
        triple_med_s=st.median(a['native']for a in tests),same_head_count=len(tests),
        phase_mean_s={k:st.mean(t['profile'][k]for t in tests)for k in tests[0]['profile']},
        phase_total_s=sum(t['native']for t in tests),phase_pictures_s=sum(t['profile']['update_picture']for t in tests))
    out=dict(stage=read(G.parents[1]/'queue.json')['stage'],lane_status=live,
        source_files=len(state['source']),helpers=len(state['camera_helpers164']),
        prefix=read(M/'prefix_audit164.json')['stats'],identical=dict(count=len(identical),steps=sum(r['n']for r in identical)),
        applied=read(H/'applied.json'),pilot=[{k:v for k,v in r.items()if k!='tests'}for r in receipts],
        diagnostic=sub,resources=metrics([json.loads(l)for l in (H/'pilot.jsonl').read_text().splitlines()]),
        checked_episodes=len(keys),video={},rates=read(M/'rates164.json'))
    for s,name in [(5,'normal'),(6,'fast')]:
        records=[read(z)for z in (S/'extension154').glob('rollouts/style%d-*79000*/formal/A/seed-*/review142.json'%s)]
        assert len(records)==192
        a=next(r for r in records if r['seed']==65)
        take=sum(len(set(r['actual_rgb_steps']))for r in records)
        steps=sum(r['steps']for r in records)
        need=steps+len(records)-take
        h=out['rates']['head'];freq=out['rates']['resume8_ticks_s']
        out['video'][name]=dict(steps=steps,real_times=take,missing=need,example_65=a['actual_rgb_steps'],
            export_s_med=st.median(r['video_seconds']for r in records),mp4_bytes=sum(r['video_bytes']for r in records),
            replay_all_head_min=[round(steps/h[x]/60,1)for x in ['eight_worker_fps','occupancy_fps']],
            extra_head_min=[round(need/h[x]/60,1)for x in ['eight_worker_fps','occupancy_fps']],
            triple_min=round(need/freq/60,1))
    print(live,sub,out['video'],flush=True)
    write(M/'evidence164.json',out)
if __name__=='__main__':evidence()
