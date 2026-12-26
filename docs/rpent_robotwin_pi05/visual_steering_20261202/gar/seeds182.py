"""Freeze the ordered seed list, sentence index, layout checksums and run-to-run pairing key."""
from pathlib import Path
from collections import Counter
import sys,json,hashlib
A=Path(__file__).resolve().parent
D=A.parent/'multi181'
sys.path[:0]=[str(A.parents[4]/'ops'),str(D)]
from size_official_cohort import read,digest

def summarize(t):
    folder=D/'tasks'/t
    tr=read(folder/'training.json');bank=read(folder/'bank.json')
    initial=[r['seed'] for r in tr];yes=bank['seeds'];no=bank['rejected']
    assert len(yes)==len(set(yes))==192
    assert initial==bank['training_seeds'] and len(initial)==50
    n=len(yes)+len(no);start=max(initial)+1
    order=initial+list(range(start,start+n-50))
    assert [v for v in order if v in set(yes)]==yes
    assert [v for v in order if v not in set(yes)]==[f['seed']for f in no]
    assert yes[-1]==order[-1]
    assert bank['sha256']==digest(bank['by_seed'])
    # A frozen layout is kept in the lab bank. Publish a checksum and link to the expert sentence.
    accepted=[];used=set()
    for seed in yes:
        r=bank['by_seed'][str(seed)]
        e=int(r['training_episode'])
        assert tr[e]['text']==r['text'] and all(r['expert'].values())
        use=r['text'];used.add(use)
        scene=r.get('initial_xyz',r.get('layout'))
        assert len(scene)>0
        accepted.append([seed,e,digest(scene)])
    overlap=[s for s in initial if s in yes]
    assert overlap==bank['training_scene_overlap']
    result=dict(task=t,protocol=bank['protocol'],origin=initial,enumerate_from=start,count=n,
       reasons=dict(Counter(i['status']for i in no)),training_overlap=len(overlap),
       added=len(yes)-len(overlap),distinct_text=len(used),final=order[-1],
       sha256=bank['sha256'],columns=['seed','sentence_from_episode','layout_digest'],ordered=accepted)
    if t=='scan_object':
        probes=[read(f)for f in (A/'warm-screen').glob('*.json')]
        records=[read(folder/'screen'/f"{s}.json")for s in order]
        accepted_warm=[r['seed']for r in records if r.get('reset_planner') and r['status']=='passed']
        pretext=[r['seed']for r in records if r.get('physical_init')=='cpu']
        assert set(accepted_warm)<=set(yes) and not set(pretext)&set(yes)
        assert all(r['status']=='no_matching_training_sentence' for r in records if r.get('physical_init')=='cpu')
        def latency(warm):
            import statistics
            rows=[r['seconds']for r in records if bool(r.get('reset_planner'))==warm and r['status']in('passed','expert_failed')]
            return dict(count=len(rows),median_s=round(statistics.median(rows),2))if rows else None
        result['screen']=dict(planner_trials=len(probes),lanes_reused=sum(bool(r.get('accepted'))for r in probes),
             mismatched=sum(any(p['mismatch']for p in r.get('probes',[])) for r in probes),
             CPU_unmatched=len(pretext),accepted_warm=accepted_warm,cold=latency(False),warm=latency(True))
    return result
if __name__=='__main__':
    selected=read(D/'order.json')[:5]
    result=[]
    for name in selected:
        if not (D/'tasks'/name/'bank.json').exists():continue
        row=summarize(name);result.append(row)
        print(row['task'],row['count'],row['reasons'],row['training_overlap'],row['distinct_text'],row['final'])
    if len(result)==5:
        (A/'banks182.json').write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')))
