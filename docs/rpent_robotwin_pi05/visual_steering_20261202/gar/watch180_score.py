"""Compare the real 40-episode unassisted rerun with pre-change inputs, plans and results."""
from pathlib import Path
import os,sys,json
import numpy as np
from collections import Counter,defaultdict
from watch180_replay import H,read,key,HERE,rows
def score(root):
    scores=[];groups=defaultdict(Counter)
    for d in rows():
        if d['model']!=90000:continue
        rel=Path('rollouts')/d['label']/'formal/A'/('seed-'+str(d['seed']))
        old,new=H/rel,root/rel
        if not (new/'result.json').exists():continue
        end=read(new/'result.json')
        at=d['t']
        chunks=list(map(json.loads,(new/'chunks.jsonl').read_text().splitlines()))
        base=list(map(json.loads,(old/'chunks.jsonl').read_text().splitlines()))
        for row in chunks:
            assert not row['gar']['goals'] and row['gar_audit']['style']==d['style'] and row['gar_audit']['cfg']==1
            assert row['end']==min(row['start']+100,end['steps'])
            assert row['gar_audit']['network_rows']==16
        counters=Counter()
        max_diff=0.
        for f in chunks:
            t=f['start']
            if t>at:break
            counters['calls']+=1
            other=next(c for c in base if c['start']==t)
            assert f['noise_seed']==other['noise_seed']
            fn='input-%04d.npz'%t
            saved=old/('proposal-%04d.npy'%t)
            with np.load(old/fn)as a,np.load(new/fn)as b:
                for k in ['head','wrists','state']:
                    counters[k]+=int(np.array_equal(a[k],b[k]))
                initial=np.load(saved)if saved.exists()else a['actions']
                diff=float(np.max(np.abs(initial-b['actions'])))
                counters['plan']+=int(diff==0)
                max_diff=max(max_diff,diff)
        with np.load(old/'executed142.npz')as a,np.load(new/'executed142.npz')as b:
            until=d['stop']
            same=all(np.array_equal(a[k][:until],b[k][:until])for k in ('issued14','qpos_target14','object_xyz'))
        new_win=bool(end['native_success'])
        case={k:v for k,v in d.items() if k not in ('label','model')}
        case.update(direct=new_win,steps=end['steps'],calls=end['calls'],same_prefix=same,proposal_max_delta=max_diff,matched=dict(counters))
        scores.append(case)
        tag='at_start' if d['stop']==at else 'end' if d['stop']==at+100 else 'mid'
        for group in ['all',d['style'],tag,d['reason']]:
            groups[group].update(episodes=1,official=d['official'],direct=new_win,both=new_win and d['official'],
                lost=not new_win and d['official'],gained=new_win and not d['official'],prefix_match=same,
                **{'before_'+k:v for k,v in counters.items()})
    kept=defaultdict(Counter)
    if len(scores)==40:
        changed={(s['style'],s['seed'])for s in scores}
        for rec in read(H/'matrix175.json')['records']:
            if int(rec['label'].split('-')[4])!=90000:continue
            style=rec['style']
            for f in (H/'rollouts'/rec['label']/'formal/A').glob('seed-*/result.json'):
                t=read(f);seed=t['seed']
                if (style,seed) in changed:continue
                chunks=list(map(json.loads,(f.parent/'chunks.jsonl').read_text().splitlines()))
                assert all(not row['gar']['goals'] and row['end']==min(row['start']+100,t['steps'])for row in chunks)
                for group in (style,'all'):
                    kept[group].update(episodes=1,original_won=t['native_success'],calls=len(chunks))
        assert kept['all']['episodes']==728 and kept['all']['original_won']==718
        hybrid={}
        for style,v in kept.items():
            other=groups[style]
            hybrid[style]=dict(original=v['original_won']+other['official'],
                 direct_reconstructed=v['original_won']+other['direct'],n=v['episodes']+other['episodes'])
        assert all(t['n']==(768 if k=='all' else 192) for k,t in hybrid.items())
        groups={k:{n:int(v) for n,v in count.items()}for k,count in groups.items()}
        (HERE/'watch180_score.json').write_text(json.dumps(dict(groups=groups,trials=scores,unchanged=kept,reconstruction=hybrid),indent=2))
    print(json.dumps(groups['all']),[s['seed']for s in scores if not s['same_prefix']])
if __name__=='__main__':
    os.nice(10)
    score(HERE/sys.argv[1])
