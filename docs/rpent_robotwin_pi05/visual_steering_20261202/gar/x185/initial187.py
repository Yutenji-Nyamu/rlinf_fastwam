"""Overlap the initial review of the next five scenes per task with RGB capture. Only exact inputs can be reused."""
from pathlib import Path
import sys,json,time,hashlib,os,collections
def prepare(d,enqueue=False):
    def read(p):return json.loads(p.read_bytes())
    root=d/'v2';spool=root/'spool'
    source=read(d/'bank.json')
    assert len(source)==480 and len({(v['t'],v['seed'],v['policy'])for v in source})==480
    jobs=[];known=0;checks=collections.Counter()
    for item in source[:60]:
        side=item['policy']
        key=f"{item['t']}-{item['seed']}-{side}"
        checks[item['t'],side]+=1
        r=d/'packets'/key
        assert item==read(r/'manifest.json') and item['frames'][0]['start']==0 and item['frames'][0]['raw']==0
        raw=(r/'view-0.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==item['frames'][0]['sha256']
        view=json.loads(raw)
        assert not view['prior'] and not view['issue'] and view['version']==1 and view['plan'].startswith('Task: ')
        view['plan']='Current style normal\n'+view['plan']
        data=json.dumps(view,ensure_ascii=False,allow_nan=False).encode()
        stamp=hashlib.sha256(data).hexdigest()
        live=root/'live'/key/'frame-000.json'
        if live.is_file():assert live.read_bytes()==data
        q=spool/f'{key}.{stamp}.query'
        if q.exists():assert q.read_bytes()==data
        if q.with_suffix('.answer').exists():
            assert read(q.with_suffix('.answer'))['input_sha']==stamp
            known+=1
        elif not q.exists():jobs.append((q,data))
    assert len(checks)==10 and set(checks.values())=={6} and known>=10
    if enqueue:
        assert not (d.parent/'recover187/gpu.done').is_file()
        assert all(time.time()-(spool/('pc-'+s)).stat().st_mtime<180 for s in ('pi','x'))
        for q,data in jobs:
            tmp=q.with_suffix('.initial')
            with tmp.open('xb') as f:f.write(data)
            os.link(tmp,q)
            tmp.unlink()
    return dict(cases=60,known=known,new=len(jobs),enqueued=enqueue,first_only=True)
if __name__=='__main__':print(json.dumps(prepare(Path(sys.argv[1]),sys.argv[2:]==['run'])))
