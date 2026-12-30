"""Re-use the exact GAR space guard with the new stage names. No additions to the reviewed file lists."""
from pathlib import Path
import sys,inspect,time,os,json
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'five182'))
import space185 as old
def enable():
    for key in ('matches','need'):
        src=inspect.getsource(getattr(old,key))
        assert src.count("'pi185_train'")==1 and src.count("'pi185_wait'")==1
        exec(compile(src.replace("'pi185_train'", "'pi185_train','pi187_train','pi187_wait'"),'<space187>','exec'),vars(old))
def check():
    owner=old.leader()
    records=old.e.load(old.EXTRA)
    cold=old.c.load(old.COLD)
    report=dict(at=time.time(),pid=os.getpid(),leader=owner[0],active=old.matches(owner),
                pending=old.need(owner),checks={'extra':len(records),'cold':len(cold)},
                freeable={d:sum(x['size']for x,_ in old.s.choices(d))+sum(x['size']for x in old.e.available(records,d))for d in ('home','data')})
    print(report,flush=True)
    return report
if __name__=='__main__':
    enable()
    if sys.argv[1:]==['check']:check()
    else:
        assert sys.argv[1:]==['watch']
        entry=check()
        assert entry['active']
        old.run()
