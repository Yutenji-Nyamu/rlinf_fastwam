"""Attach the validated 3 x 5 runner to guided selection only, with a local fallback."""
import hashlib
import json
from pathlib import Path
import os
import sys

BEFORE='1d737dae182ff68ed3f5bbdafead696cb843c11123247d6e29da519cf0d8dcb2'
LINE='        cmd = [q.PY, "-Bu", str(q.OPS / runner), "select", "--output", str(output)]'
ADDITION='''
        fast = ROOT / "native141"
        if guided and (fast / "accepted.json").is_file() and os.getenv("GAR_FRESH_DISPLAY") != "1":
            cmd = [q.PY, "-Bu", str(fast / "matrix141.py"), "select", "--ops", str(q.OPS),
                   "--output", str(output)]'''
FILES=('matrix141.py','resident141.py','group141.py','display141.py','start139.py')

def changed(src):
    assert hashlib.sha256(src.encode()).hexdigest()==BEFORE and src.count(LINE)==1
    code=src.replace(LINE, LINE+ADDITION)
    compile(code,'gar_train117.py','exec')
    return code

def certify(root, trial):
    report=json.loads((trial/'paired/verified.json').read_bytes())
    ok=json.loads((trial/'group.json').read_bytes())
    assert ok['code']==0 and ok['cards']==[5,6]
    a,b=report['reports']
    assert (a['budget'],b['budget'])==(3,4)
    # A batch containing a later request must go to the real model as a whole.
    rows=[json.loads(l) for j in (trial/'paired').glob('rollouts/*-k4-*/formal/A/batches-g*.jsonl')
          for l in j.read_bytes().splitlines()]
    matched=set()
    eligible=set()
    for batch in rows:
        entries=[(r['seed'],r['call']) for r in batch['requests']]
        if batch.get('source')=='exact-K3':
            assert batch['executed_model_calls']==0
            matched.update(entries)
        if all(c<=2 for _,c in entries):
            eligible.update(entries)
    assert matched==eligible and 0<len(matched)==b['hits']<=16 and not a['hits']
    for group in [a,b]:
        assert sorted(row['seed'] for row in group['cases'])==[61,553,563,1008,1176,1258,1519,1873]
        assert group['requests']==sum(r['calls'] for r in group['cases'])
        assert all(r['exact'] and r['reuse']==(group is b) for r in group['cases'])
    digests={}
    for name in FILES:
        data=(root/name).read_bytes()
        if name!='matrix141.py':assert data==(trial/name).read_bytes()
        digests[name]=hashlib.sha256(data).hexdigest()
    return dict(scenes=8,budgets=[3,4],calls=a['requests']+b['requests'],hits=b['hits'],files=digests)

def main(path,trial):
    root=Path(__file__).resolve().parent
    assert root.name=='native141' and path.name=='gar_train117.py' and path.is_file()
    assert path==path.resolve() and path.stat().st_uid==os.getuid()
    assert trial.parent==root.parent
    receipt=certify(root,trial)
    old=path.read_text()
    new=changed(old)
    target=root/'accepted.json'
    with target.open('x') as f:
        json.dump(receipt,f)
    tmp=path.with_suffix('.new141')
    with tmp.open('x') as f:
        f.write(new)
        f.flush()
        os.fsync(f.fileno())
    tmp.chmod(path.stat().st_mode & 0o777)
    assert path.read_text()==old and tmp.read_text()==new
    os.replace(tmp,path)
    assert path.read_text()==new
    print('Adopted',receipt['calls'],receipt['hits'],hashlib.sha256(new.encode()).hexdigest())

if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
