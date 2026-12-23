"""Carry the measured width into the 80k boundary. Keep the real, full-input smoke before step one."""
from pathlib import Path
import json,sys,os,time
import arm159 as a
from handoff158 import G,M,read,write,sha,inputs,J
from serve159 import choose
H=G/'handoff160'
def main(apply):
    a.arm('verify')
    q158=M/'queue158.json'
    q159=M/'queue159.json'
    prior=read(q158)
    queue=read(q159)
    short=H/'decision.json'
    r=read(short)
    assert r['step']==78500 and r['choice']==[[32,12]]and choose(r['trials'])==[(32,12)]
    assert r['inputs']==read(H/'same-ready.json')['inputs'] and r['unique']==124
    assert r['trials'][0]['conflict']==[0,0] and r['trials'][0]['updated']
    assert read(H/'lane-plan.json')['episodes']==390 and not (a.D/'pause').exists()
    for l in (12,6):
        log=max((G/f'probe160-64-{l}').glob('trials/*/probe152/launches/*/driver.log'))
        assert 'CUDA out of memory' in log.read_text(errors='replace')
    old=a.ORIG.read_text()
    assert old.replace(a.POINT,a.NEW)==a.H.read_text()
    start=old.index("    subprocess.run([PY,'-Bu',M/'dense158.py','exclusive']")
    keep=old[start:old.index('    result=dict(capture_s=',start)]
    text=old[:start]+"""    # Native cameras stay alive per seed. The original two validators still check every episode.
    if sha(M/'sweep160.py')==%r:
        try:subprocess.run([PY,'-Bu',M/'sweep160.py','run'],cwd=B,env=ENV,check=True)
        except Exception:traceback.print_exc()
        idle()
"""%sha(M/'sweep160.py')+keep+"""    proof=G/'handoff160/decision.json'
    assert sha(proof)==%r
    measured=read(proof)
    assert measured['choice']==[[32,12]] and measured['step']==78500
    result=dict(capture_s=time.time()-t,capture=stats(t),trials=measured['trials'],formal=False,source='real_78500',selection=measured['choice'])
    write(M/'short158.json',result)
    idle()
    status('production_probe_159',batch=32,layers=12)
"""%sha(short)+old[old.index("if __name__=='__main__':",start):]
    src=text.replace(a.POINT,a.NEW)
    assert src.count(a.NEW)==1 and src.replace(a.NEW,a.POINT)==text
    for s in [text,src]:compile(s,'handoff158.py','exec')
    assert src.count("M/'serve159.py','run'")==1
    if apply:
        backup=H/'before-160'
        backup.mkdir()
        paths=[a.H,a.ORIG,q158,q159]
        for p in paths:write(backup/p.name,p.read_text())
        a.arm('verify')
        try:
            write(a.ORIG,text)
            write(a.H,src)
            prior['source'][str(a.H.relative_to(G))]=sha(a.H)
            assert prior['source']==inputs()
            queue.update(previous=sha(a.ORIG),hook=sha(a.H),timing=sha(short),selected=r['choice'],sweep=sha(M/'sweep160.py'))
            queue['stages']=['real_B32_B64_done_78500']+[s for s in queue['stages']if s!='short_B32_B64']
            write(q158,prior);write(q159,queue)
            a.arm('verify')
            assert sha(a.H)==queue['hook'] and read(q159)==queue
        except BaseException:
            for p in paths:write(p,(backup/p.name).read_text())
            raise
        write(H/'attached.json',dict(time=time.time(),saved=read(J/'retention118.json')['latest'],
              steps=queue['steps'],groups=queue['groups'],selection=r['choice'],hook=sha(a.H),source=sha(short),stages=queue['stages']))
    print('160 ready',apply,queue.get('selected'),queue['stages'],flush=True)
if __name__=='__main__':main(sys.argv[1]=='start')
