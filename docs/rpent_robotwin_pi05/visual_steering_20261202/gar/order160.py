"""Rotate whole seed groups so that the first download is ready on the first pass."""
from pathlib import Path
import json,time,sys
from handoff158 import G,M,D,read,write,sha,inputs
import arm159 as a
from pack159 import groups
from stream160 import FIRST
H=G/'handoff160'
def order(start):
    a.arm('verify')
    prev=read(M/'queue159.json')
    current=read(M/'queue158.json')
    sweep=M/'sweep160.py'
    src=sweep.read_text()
    assert sha(sweep)==prev['sweep'] and FIRST not in src
    keys=[r['key']for r in groups()[FIRST]]
    assert len(keys)==7
    point="    for group in sorted(by.values(),key=weight,reverse=True):"
    code="""    # Start one small volume immediately while still balancing the remaining seed groups.
    first=set(%r)  # GAR159-fast-03.zip
    def priority(rows):
        return (int(any(r['key'] in first for r in rows)),weight(rows))
    for group in sorted(by.values(),key=priority,reverse=True):"""%keys
    assert src.count(point)==1
    text=src.replace(point,code)
    import sweep160
    env=dict(vars(sweep160))
    exec(compile(text,'sweep160.py','exec'),env)
    p=env['plan'](8,True)
    assert set(keys)<={i[0][0]for i in p['workers']}
    assert p['episodes']==390 and p['ticks']==105852 and max(p['load'])/min(p['load'])<1.13
    print('first',keys,'plan',p['load'],flush=True)
    if not start:return
    paths=[sweep,a.H,a.ORIG,M/'queue158.json',M/'queue159.json']
    backup=H/'before-first'
    backup.mkdir()
    for f in paths:write(backup/f.name,f.read_text())
    a.arm('verify')
    try:
        write(sweep,text)
        for f in (a.ORIG,a.H):
            old=f.read_text()
            assert old.count(prev['sweep'])==1
            new=old.replace(prev['sweep'],sha(sweep))
            compile(new,f.name,'exec');write(f,new)
        current['source'][str(a.H.relative_to(G))]=sha(a.H)
        assert current['source']==inputs()
        prev.update(sweep=sha(sweep),hook=sha(a.H),previous=sha(a.ORIG))
        write(paths[-2],current);write(paths[-1],prev)
        a.arm('verify')
        write(H/'lane-plan.json',p)
        write(H/'order.json',dict(time=time.time(),hook=sha(a.H),sweep=sha(sweep),load=p['load'],first=keys))
    except BaseException:
        for f in paths:write(f,(backup/f.name).read_text())
        raise
    print('ordered',prev['selected'],sha(sweep))
if __name__=='__main__':order(sys.argv[1]=='start')
