"""Refresh only the pending camera recipe after validating the source of every prompt."""
from handoff158 import *
def refresh():
    from ledger158 import run
    run()
    r=read(M/'ledger158.json')
    assert r['alternate_language']==289 and len(r['episodes'])==370
    old=read(M/'queue158.json')
    q=read(Q)
    assert q['stage']=='gar152_extend154'and q['cards']==[5,6]and q['target']==80000
    assert not (D/'started').exists() and read(J/'retention118.json')['latest']<80000
    assert sha(F)==old['hook']and sha(ORIGINAL)==BASE
    assert F.read_text().replace(ONCE,'')==ORIGINAL.read_text()
    current=inputs()
    assert sorted(k for k in current if current[k]!=old['source'][k])==['review146/dense158.py']
    assert old['source']['review146/dense158.py']=='82825cd7768aa9d349a19460b08e62a1f26ddb8cae8a627d3337a8f98949b860'
    from plan158 import commands
    for x in read(D/'plan.json'):
        assert hashlib.sha256(commands(x).tobytes()).hexdigest()==x['control']
    assert r['plan']==sha(D/'plan.json') and r['manifest']==sha(D/'manifest.json')
    from dense158 import scene
    assert 'match152.json'in scene.__code__.co_consts
    old.update(source=current,validated_text=len(r['episodes']),verified=time.time())
    write(M/'queue158.json',old)
    assert read(M/'queue158.json')['source']==inputs()
    print('verified',len(r['episodes']),old['status'],flush=True)
if __name__=='__main__':refresh()
