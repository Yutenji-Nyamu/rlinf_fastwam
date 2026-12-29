"""Paired five-task reports as each of the ten main channels completes."""
from pathlib import Path
import json, time, statistics
def record_core(t,primary,plain,rev,folder,mid,w):
    h=Path(__file__).resolve().parents[2]/'handoff182'
    bank=mid.bank(t)
    seeds=mid.PANEL[t]['seeds']
    assert len(seeds)==48
    fresh=set(json.loads((h/'poolplus186/full/holdout.json').read_bytes())[t]['after'])
    native=json.loads((h/'native186/scores'/str(t)/'native.json').read_bytes())
    orig={r['seed']:r['success']for r in native['cases']}
    fields=['reset_s','wall','preview_s','execution_s','policy_s','pixels_s']
    doc=dict(version=186,step=50000,revision=rev,task=w.TASKS[t],time=time.time(),n=48,
        outside_pool=len(fresh),rows=[])
    wins={}
    for key,path in [('autonomous',plain),('reactive',primary)]:
        missing,rows=w.receipts(path,t,[5],seeds,rev,bank)
        assert not missing and len(rows)==48 and all(r['settle']==200 for r in rows)
        wins[key]={r['seed'] for r in rows if r['success']}
        doc[key]=dict(success=len(wins[key]),stable=sum(bool(r['success'] and r['stable']) for r in rows),
            without_overlap=len(wins[key]&fresh),gain_vs_native=sorted(v for v in wins[key] if not orig[v]),
            loss_vs_native=sorted(v for v in seeds if orig[v] and v not in wins[key]),
            seconds={k:round(statistics.median(r[k]for r in rows),3) for k in fields},
            solved=sum(r.get('planner',{}).get('solved',0)for r in rows),
            replayed=sum(r.get('planner',{}).get('replayed',0)for r in rows),
            steps=sum(r['steps'] for r in rows),calls=sum(len(r['calls']) for r in rows))
    a,b=wins['autonomous'],wins['reactive']
    doc.update(rescued=sorted(b-a),regressions=sorted(a-b),both_failed=sorted(set(seeds)-a-b),
        rows=[dict(seed=s,outside_pool=s in fresh,native=bool(orig[s]),autonomous=s in a,reactive=s in b)for s in seeds])
    w.save(folder/f'core-{t}.json',doc)
    print('paired core',t,len(a),len(b),'rescued',len(b-a),'regressions',len(a-b),flush=True)
