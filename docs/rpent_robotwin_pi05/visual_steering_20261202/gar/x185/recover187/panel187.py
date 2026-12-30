"""Optional fresh 5 x 48 panel. No access to outcomes, changes to existing panels or queue."""
from pathlib import Path
import sys,json,hashlib
BASE=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
def build():
    gar=BASE.parents[1]
    sys.path.insert(0,str(BASE.parent))
    from native48 import noise_seed
    old=read(BASE.parent/'native48.json')
    additions={tuple(map(int,key.removeprefix("repair185-").split("-")))
               for batch in read(gar/'archive185/delta185-sealed.json')['files'].values()
               for key in batch.get('keys',[])}
    assert len(additions)==86
    tasks=[]
    for t,(split,bank,p)in enumerate(zip(read(gar/'splits182.json'),read(gar/'banks182.json'),old['tasks'],strict=True)):
        task=bank['task'];by_seed={seed:(i,h)for seed,i,h in bank['ordered']}
        assert split['task']==p['task']==task and bank['sha256']==p['bank_sha256']
        assert len(set(h for i,h in by_seed.values()))==192
        exclude={seed for seed,*_ in p['cases']}
        fresh={r['seed'] for r in split['items']if r['mark']=='new'}-exclude
        fresh={s for s in fresh if (t,s)not in additions}
        assert len(fresh)>=48
        # Continue the 182 deterministic ranking with its original salt on the remaining new scenes.
        ordered=sorted(fresh,key=lambda s:hashlib.sha256(f'gar182-midpoint-v1/{task}/{s}'.encode()).digest())
        cases=[[s,*by_seed[s],'new',False,str(noise_seed(task,s,1))]for s in ordered[:48]]
        assert not {c[2]for c in cases}&{c[2]for c in p['cases']}
        tasks.append(dict(task=task,bank_sha256=p['bank_sha256'],remaining=len(ordered),cases=cases))
    return dict(version='additional-untrained-187-v1',columns=old['columns'],tasks=tasks)
def check(root,deck,panel):
    sys.path.insert(0,str(root/'native186'))
    from native48 import check_bank
    sources=read(deck/'joint185/dense158/manifest159.json')
    studied={(r['t'],int(r['seed']))for r in sources if r['seed'] is not None}
    counts=[]
    for i,t in enumerate(panel['tasks']):
        check_bank(t,root/'multi181/tasks'/t['task']/'bank.json')
        selected={s for s,*_ in t['cases']}
        assert len(selected)==48
        counts.append(len([s for s in selected if(i,s)in studied]))
    assert counts==[0]*5,counts
    return dict(candidates=[t['remaining']for t in panel['tasks']],eligible=sum(len(t['cases'])for t in panel['tasks']),
                overlaps=counts,rows=len(sources),checked='bank hashes, instruction, layout, original exclusion and appended trajectories')
if __name__=='__main__':
    if len(sys.argv)==1:
        result=build()
        (BASE/'panel187.json').write_bytes((json.dumps(result,separators=(',',':'))+'\n').encode('utf8'))
        print([t['remaining']for t in result['tasks']])
    else:
        m=BASE.parent
        print(json.dumps(check(m,m.parent/'handoff182/pool187'/sys.argv[1],read(BASE/'panel187.json'))))
