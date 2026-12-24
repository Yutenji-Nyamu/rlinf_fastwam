"""Publish only verified whole volumes from complete route groups, using the existing GAR159 release."""
from pathlib import Path
import sys,os,time
from switch155 import M,G,read,write
from stream160 import TARGET,ROOT,D,groups,make_one,publish
from recap162 import inspect
def main():
    assert TARGET.resolve()==TARGET and TARGET.stat().st_uid==os.getuid()
    assert not (G/'handoff159/pub159.py.pid').exists()
    old=Path('/proc',(M/'stream160.py.pid').read_text().strip(),'cmdline')
    assert not old.exists() or os.fsencode(M/'stream160.py') not in old.read_bytes().split(bytes(1))
    rows=read(D/'manifest159.json')
    done={p.parent.name for p in D.glob('*/pass.json')}
    pending={x.get('group')for x in rows if x['key']not in done and x.get('group')}
    candidates=[(k,v)for k,v in groups().items()if k not in read(M/'public159.json')['files']
       and all(r['key']in done and r.get('group')not in pending for r in v)]
    print('full group volumes',[(k,len(v))for k,v in candidates],flush=True)
    if sys.argv[1]=='check':return
    assert sys.argv[1]=='start'
    report=inspect(rows)
    assert report['checked']>=212
    for k,v in candidates:
        if (G/'handoff159/pub159.py.pid').exists():break
        path=make_one(k,v)
        for n in range(3):
            try:
                publish(k,path,v)
                break
            except Exception as exc:
                print(k,n,type(exc).__name__,flush=True)
                if n==2:raise
                time.sleep(12*(n+1))
        write(M/'progress162.json',dict(time=time.time(),last=k,verified=len(read(M/'public159.json')['files'])))
if __name__=='__main__':main()
