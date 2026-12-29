"""Arm a one-time post-native recheck without changing either model's schedule or training RNG."""
from recheck186 import A,P,D,N,H,save,read,digest,change
from pathlib import Path
import time,os


def arm():
    tool=P/'ahead-src/recheck186.py'
    marker=P/'locked186-schedule.json'
    entry=D/'train142.py'
    record=D/'production.json'
    pr=read(record)
    f=read(A/'foreground.json')
    assert f['name']=='pi185_train' and f['phase']=='run'
    assert f['pid']==read(N/'queue.json')['owner']==int((A/'run182.pid').read_text())
    assert not any(A.glob('hold.*')) and not marker.exists()
    assert not (D/'adopt185.json').exists() and not (P/'locked186-start.json').exists()
    assert all(digest(D/name)==sha for name,sha in pr['code'].items())
    text=entry.read_text()
    prefix="""    if sys.argv[1]=='fill' and HERE.name=='main185-joint-64-12':
        slot186=HERE.parent/'handoff182/pi185'
        if ((slot186/'locked186-schedule.json').exists() and
                (slot186.parent/'native186/done.json').exists() and
                not (slot186/'locked186-start.json').exists() and
                not (slot186/'locked186-error.json').exists()):
            with (slot186/'locked186.log').open('ab') as stream:
                ret186=subprocess.run([sys.executable,'-Bu',slot186/'ahead-src/recheck186.py'],
                    env=ENV,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream)
            if ret186.returncode:
                sys.path.insert(0,str(HERE.parent/'review146/five182'))
                import switch128
                switch128.idle()
                print('locked186 returned',ret186.returncode,flush=True)
"""
    pivot="    main(sys.argv[1])"
    updated=change(text,pivot,prefix+pivot)
    assert updated.replace(prefix,'')==text
    compile(updated,entry.name,'exec')
    before=P/'before-lockstep186'
    before.mkdir()
    for file in (entry,record):
        (before/file.name).write_bytes(file.read_bytes())
    new=entry.with_suffix('.next')
    new.write_text(updated)
    assert f==read(A/'foreground.json') and digest(entry)==pr['code'][entry.name]
    new.replace(entry)
    pr['code'][entry.name]=digest(entry)
    save(record,pr)
    assert all(digest(D/name)==sha for name,sha in read(record)['code'].items())
    save(marker,dict(sha=digest(tool),ahead=digest(D/'ahead185.py'),owner=f['pid'],
         after='native panel complete, later fill only',earliest=read(H/'joint185/active/64-6/map.json')['lo'],
         time=time.time()))
    print(read(marker),read(A/'foreground.json')['phase'])


if __name__=='__main__':arm()
