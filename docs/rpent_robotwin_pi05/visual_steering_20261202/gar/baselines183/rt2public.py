"""Recount the public Fast-RUA train split using only its annotations and offsets."""
from pathlib import Path
import sys,json,collections,hashlib
def count(index,records):
    raw=index.read_bytes()
    entries=[json.loads(line) for line in raw.splitlines() if line.strip()]
    a=[x for x in entries if x['id'].startswith('robotwin/')]
    start,stop=a[0]['offset'],a[-1]['offset']+a[-1]['bytes']
    assert sum(e['bytes'] for e in a)==stop-start
    h=hashlib.sha256();counts=collections.Counter();episodes={};drawer=[]
    with records.open('rb') as f:
        # A byte range containing only the contiguous RT2 part is sufficient.
        offset=0 if records.stat().st_size==stop-start else start
        f.seek(offset)
        for meta in a:
            assert f.tell()==offset+meta['offset']-start
            data=f.read(meta['bytes']);h.update(data);item=json.loads(data)
            assert meta['id']==item['id']
            d=item['meta'];assert d['benchmark']=='robotwin'
            task=d['task'];counts[task]+=1
            ep=d['episode'];props=(task,d['seed'],d['episode_success'])
            assert episodes.setdefault(ep,props)==props
            if task=='put_object_cabinet' and not d['turn_index']:
                drawer.append(dict(id=ep,seed=d['seed'],success=d['episode_success']))
    assert len(set(r['id'] for r in drawer))==sum(t=='put_object_cabinet' for t,_,_ in episodes.values())
    return dict(source='Haodong082399/Fast-RUA-SFT-Action',split='train',index_sha256=hashlib.sha256(raw).hexdigest(),
        rt2_bytes=[start,stop-1],rt2_sha256=h.hexdigest(),rt2_episodes=len(episodes),rt2_turns=len(a),
        rt2_tasks=len(counts),drawer=drawer,drawer_turns=counts['put_object_cabinet'],task_counts=sorted(counts.items()))
if __name__=='__main__':
    result=count(Path(sys.argv[1]),Path(sys.argv[2]))
    if len(sys.argv)>3:
        assert json.loads(json.dumps(result))==json.loads(Path(sys.argv[3]).read_bytes())
    print(json.dumps(result,indent=2))
