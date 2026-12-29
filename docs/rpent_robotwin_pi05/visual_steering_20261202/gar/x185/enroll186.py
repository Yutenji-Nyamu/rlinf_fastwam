"""Enrol a native baseline at a verified full segment boundary in the existing lease."""
from pathlib import Path
import hashlib, time, os
import native_panel186 as n
from native_panel186 import read,save,HERE,D,O,w,A

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def arm():
    owner=read(A/'foreground.json')
    assert owner['phase']=='run' and owner['part']==4 and owner['to']==21000
    assert owner['pid']==int((A/'run182.pid').read_text()) and owner['name']=='pi185_train'
    assert str(A/'start185.py').encode() in Path('/proc',str(owner['pid']),'cmdline').read_bytes().split(b'\0')
    assert read(w.Q)['pid']==owner['pid'] and not any(A.glob('hold.*'))
    checked=n.check()
    checked.update(first=owner['to'],owner=owner['pid'],code={k:sha(HERE/k) for k in
        ('native_panel186.py','native_service186.py','native48.py','native48.json')})
    old=read(D/'production.json')
    assert all(sha(D/f)==h for f,h in old['code'].items())
    assert not O.exists()
    entry=D/'train142.py'
    src=entry.read_text()
    pivot='    main(sys.argv[1])'
    assert src.count(pivot)==1
    insertion="""    if sys.argv[1]=='fill' and HERE.name=='main185-joint-64-12':
        base186=HERE.parent/'handoff182/native186'
        if (base186/'queue.json').is_file() and not (base186/'done.json').exists() and not (base186/'blocked.json').exists():
            with (base186/'driver.log').open('ab') as stream:
                ret186=subprocess.run([sys.executable,'-Bu',HERE.parent/'review146/native186/native_panel186.py','fill'],
                    cwd=HERE.parent/'review146/native186',env=dict(ENV,PYTHONPATH=''),
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=stream)
            if ret186.returncode:
                sys.path.insert(0,str(HERE.parent/'review146/five182'))
                import switch128
                switch128.idle()
                print('native186 returned',ret186.returncode,flush=True)
"""
    new=src.replace(pivot,insertion+pivot)
    compile(new,entry.name,'exec')
    assert new.replace(insertion,'')==src
    pr=read(A/'priority.json')
    q=read(w.Q)
    assert pr['cards']==q['cards']==[5,6] and q['order']==pr['schedule']
    assert not any('native186' in x for x in q['order'])
    O.mkdir()
    restore=O/'before'
    restore.mkdir()
    for x in (entry,D/'production.json',A/'priority.json',w.Q):
        (restore/x.name).write_bytes(x.read_bytes())
    next_file=entry.with_suffix('.next')
    next_file.write_text(new)
    assert read(A/'foreground.json')==owner and read(w.Q)==q and sha(entry)==old['code'][entry.name]
    next_file.replace(entry)
    old['code'][entry.name]=sha(entry)
    save(D/'production.json',old)
    assert all(sha(D/f)==h for f,h in read(D/'production.json')['code'].items())
    pr['schedule'][0:1]=['pi185 train to 21000, resume from each complete checkpoint',
         'native186 X-VLA RT2 5 x 48 in next segment break, resume outstanding tasks first',
         'pi185 continue B64 to 125000, no midterm, save every 500']
    pr['modified']=time.strftime('%m-%d %H:%M:%S')
    q['order']=pr['schedule']
    save(A/'priority.json',pr)
    save(w.Q,q)
    save(O/'queue.json',checked)
    print('queued',read(O/'queue.json')['first'],read(w.Q)['order'])
    assert read(A/'foreground.json')==owner and read(A/'priority.json')['schedule']==read(w.Q)['order']
if __name__=='__main__':arm()
