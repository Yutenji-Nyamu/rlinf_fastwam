"""Keep the existing capacity reader's completion notification at the end of capture."""
from switch155 import G,M,read,write
from handoff158 import sha,inputs
import arm159 as a
import os,time,sys
from pathlib import Path
H=G/'handoff160'
def notify():
    a.arm('verify')
    pid=int((M/'capacity158.py.pid').read_text())
    proc=Path('/proc',str(pid))
    assert proc.stat().st_uid==os.getuid() and os.fsencode(M/'capacity158.py') in (proc/'cmdline').read_bytes().split(bytes(1))
    assert ".endswith('return_to_eval154')" in (M/'capacity158.py').read_text()
    orig="status('production_probe_159',batch=32,layers=12)"
    new="status('return_to_eval154',batch=32,layers=12,next_stage='production_probe_159')"
    edits=[a.ORIG,a.H,M/'queue158.json',M/'queue159.json']
    old=[q.read_text()for q in edits]
    assert all(s.count(orig)==1 for s in old[:2])
    prev,active=[read(q)for q in edits[2:]]
    assert active['hook']==sha(a.H) and not (a.D/'started').exists()
    try:
        for q,s in zip(edits[:2],old[:2]):
            src=s.replace(orig,new)
            compile(src,q.name,'exec');write(q,src)
        prev['source'][str(a.H.relative_to(G))]=sha(a.H)
        assert prev['source']==inputs()
        active.update(hook=sha(a.H),previous=sha(a.ORIG))
        write(edits[2],prev);write(edits[3],active)
        a.arm('verify')
        write(H/'signal.json',dict(time=time.time(),hook=sha(a.H),previous=sha(a.ORIG),then=active['stages']))
        print('capacity event retained',active['selected'],flush=True)
    except BaseException:
        for q,s in zip(edits,old):write(q,s)
        raise
if __name__=='__main__' and sys.argv[1]=='start':notify()
