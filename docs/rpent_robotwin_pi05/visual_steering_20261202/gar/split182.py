"""Score the original 192 scenes unchanged and show separate slices by appearance in the training pool."""
from pathlib import Path
from collections import Counter,defaultdict
import json,re,sys
A=Path(__file__).resolve().parent
M=A.parent
G=M.parent
D=M/'multi181'
F=M/'round181order'
H=G/'handoff182'
def load(file):return json.loads(file.read_bytes())
def save(file,obj):
    tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False));tmp.replace(file)
def roster():
    seen=defaultdict(Counter)
    pool=F/load(F/'next.json')['default']
    old=load(G/'train174-32-12/mix143.json')['all']
    assert len(old)==108
    tasks=load(D/'order.json')[:5]
    for i,name in enumerate(tasks):
        teacher=load(D/'tasks'/name/'training.json')
        assert len(teacher)==50
        for row in teacher:
            seen[i,row['seed']]['expert']+=1
            if i:
                copy=load(A/'normal'/str(i)/str(row['episode'])/'meta.json')
                assert copy['seed']==row['seed']
    for row in old:
        if row['pool']=='raw':continue
        seed=int(re.search(r'(?:_|-)(\d+)$',row['scene'])[1])
        seen[0,seed]['recovery']+=1
    for row in load(pool/'dense158/manifest159.json'):
        seen[0,int(row['seed'])][row['style']]+=1
    for row in load(A/'study.json')['items']:
        seen[row['t'],int(row['seed'])][row['style']]+=1
    assert sum(sum(r.values())for r in seen.values())==2713
    rows=[]
    for t,name in enumerate(tasks):
        bank=load(D/'tasks'/name/'bank.json')
        data=[]
        for seed in bank['seeds']:
            item=seen[t,seed]
            tag='expert' if item['expert'] else 'derived' if item else 'new'
            data.append(dict(seed=seed,mark=tag,episodes=dict(item)))
        count=Counter(x['mark']for x in data)
        assert len(data)==len(set(x['seed']for x in data))==192
        rows.append(dict(t=t,task=name,episodes=sum(sum(r.values())for (i,_),r in seen.items() if t==i),
                        counts=dict(count),items=data))
    return rows
def score(mode):
    assert mode in ('joint','single')
    directory=H/mode/'scores'
    stats=[]
    for task in roster()[:5 if mode=='joint'else 1]:
        t=task['t']
        for ckpt in sorted(p for p in directory.glob('[0-9]*')if p.is_dir()):
            for path in sorted((ckpt/str(t)).glob('[5-8]')):
                by=defaultdict(list)
                for example in task['items']:
                    src=path/str(example['seed'])/'result.json'
                    if not src.is_file():continue
                    x=load(src)
                    assert x['seed']==example['seed'] and not x['errors'] and x['task']==task['task']
                    for tag in ('all',example['mark']):by[tag].append(int(x['success']))
                stats.append(dict(t=t,step=int(ckpt.name),channel=int(path.name),
                                  scores={k:[sum(v),len(v)]for k,v in by.items()}))
    save(directory/'slices.json',stats)
    return stats
if __name__=='__main__':
    if len(sys.argv)==1:
        rows=roster();save(A/'splits182.json',rows)
        for r in rows:print(r['task'],r['episodes'],r['counts'])
    else:print('groups',len(score(sys.argv[1])))
