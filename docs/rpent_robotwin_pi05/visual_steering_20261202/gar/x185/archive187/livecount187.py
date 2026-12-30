"""Current progress paired by identical (task, seed). Write only numeric receipts."""
from pathlib import Path
import sys,json,time,collections,statistics
U=Path(__file__).resolve().parent
H=U.parents[1]/'handoff182'
sys.path.insert(0,str(H/'astra187'))
from metrics187 import summary
root=H/'astra187/v2'
read=lambda p:json.loads(p.read_bytes())
def sample():
    b=summary()
    rows=b.pop('receipts')
    done={};waiting=[]
    status=read(root/'progress.json')
    for a in rows:
        t,n,side=a['key'].split('-')
        if a['success']is not None:
            done.setdefault(t+'-'+n,{})[side]={k:a[k]for k in ('success','stable','steps','calls','edits','accepted','seconds','wall')}
    for k in sorted(status['active']):
        p=root/'live'/k
        if (p/'result.json').is_file():continue
        data=read(p/'trace.json')if (p/'trace.json').is_file()else []
        waiting.append(dict(key=k,calls=len(data),last_start=data[-1]['start']if data else None))
    both={k:d for k,d in done.items()if len(d)==2}
    joint={}
    for side in ['pi','x']:
        a=[x[side]for x in both.values()]
        if not a:continue
        joint[side]=dict(n=len(a),success=sum(d['success']for d in a),kept=sum(d['stable']and d['success']for d in a),
                         median_calls=statistics.median(d['calls']for d in a),wall_s=round(statistics.median(d['wall']for d in a),2))
    bank=H/'poolplus186/full/x186/eval/step-050000/scores'
    existing=[len(list(bank.glob('reactive/*/'+str(k)+'/*/result.json')))for k in (5,6,7,8)]
    a=read(root/'live/2-129-pi/trace.json')
    first=[x for x in a if x['start']==0]
    flagged=sum('整组'in h['answer'].get('progress_feedback','')for h in first)
    b.update(paired=joint,finished=done,active=waiting,unassigned=status['remaining'],style_counts=existing,
          client_heartbeat_s={p.name:int(time.time()-p.stat().st_mtime)for p in (root/'spool').glob('pc-*')},
          basket129_first=dict(calls=len(first),seconds=round(sum(h['answer']['seconds']for h in first),2),
               inputs=sum(h['answer']['usage'].get('input_tokens',0)for h in first),outputs=sum(h['answer']['usage'].get('output_tokens',0)for h in first),
               ik_feedback=flagged,final_decision=first[-1]['answer']['decision']))
    return b
if __name__=='__main__':
    r=sample()
    (U/'live187.json').write_text(json.dumps(r,ensure_ascii=False,indent=1)+'\n')
    print(r['server'],r['paired'],r['basket129_first'])
    for s in ('pi','x'):print(s,r['totals'][s],r['counts'][s])
    print(r['active'])
