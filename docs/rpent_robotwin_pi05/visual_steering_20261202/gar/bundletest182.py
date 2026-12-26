"""Exercise dispatch, per-weight receipts, resume and counts against real frozen scenes. No GPU."""
import json, tempfile, shutil
from pathlib import Path
from unittest.mock import patch
import eval182 as engine
def main():
    original=engine.W/'throughput-check/prime'
    sha=engine.read(original.parent/'model.json')['sha256']
    bank=engine.read(engine.D/'tasks'/engine.TASKS[0]/'bank.json')
    for size in [2,24]:
        for ports in [1,3]:
            with tempfile.TemporaryDirectory(dir=engine.A)as s:
                paths=[Path(s)/str(i) for i in range(ports)]
                for p in paths:p.mkdir()
                src=next(original.glob('clients-0-*'))
                d=paths[0]/src.name;d.mkdir()
                for item in ['resources.jsonl','current.json']:
                    shutil.copyfile(src/item,d/item)
                seen=set()
                def relay(base,services,t,work,lanes,routes):
                    assert len(routes)==ports
                    assert base==paths[0] and t==0
                    for seed,options in work:
                        assert seed in bank['seeds'][:size]
                        for i,ch in options:
                            dest=Path(routes[i]['out'])
                            assert dest==paths[i] and routes[i]['offset']==10*i
                            key=(seed,ch,i)
                            assert key not in seen
                            seen.add(key)
                            a=original/'0/5'/str(seed)
                            b=dest/'0'/str(ch)/str(seed)
                            b.mkdir(parents=True,exist_ok=True)
                            r=engine.read(a/'result.json')
                            assert r['checkpoint']==sha
                            r.update(channel=ch,checkpoint=routes[i]['revision'])
                            engine.save(b/'result.json',r)
                            (b/'tape.npz').symlink_to(a/'tape.npz')
                ex=[(d,sha+str(i),[5])for i,d in enumerate(paths[1:],1)]
                def groups():
                    ans=engine.group(paths[0],0,[5,6,7,8],None,16,sha,size,ex)
                    return ans if ex else [ans]
                with patch.object(engine,'wave',relay):
                    first=groups()
                    count=size*(3+ports)
                    assert sum(x['total']for x in first)==len(seen)==count
                    assert all(x['shared_total']==count for x in first)
                    assert first==groups()
                    seed=bank['seeds'][1]
                    gone=(seed,5,ports-1)
                    (paths[-1]/'0/5'/str(seed)/'result.json').unlink()
                    (paths[-1]/'0/5'/str(seed)/'tape.npz').unlink()
                    seen.remove(gone)
                    assert first==groups() and gone in seen
                    print('dispatch',size,ports,count,'ok')
if __name__=='__main__':main()
