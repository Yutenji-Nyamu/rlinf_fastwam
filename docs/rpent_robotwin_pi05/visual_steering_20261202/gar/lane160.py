"""Measure completed camera ticks using only live, identified pilot processes."""
import os,signal,time,sys,json,re
from pathlib import Path
from switch155 import G,M,read,write
H=G/'handoff160'
D=M/'dense158'
def live():
    q=read(G.parents[1]/'queue.json')
    assert q['stage']=='gar152_trial160' and q['cards']==[5,6]
    root=int((M/'early160.py.pid').read_text())
    assert q['pid']==root
    def children(p):
        return set(int(c) for t in Path('/proc',str(p),'task').glob('*/children')for c in t.read_text().split())
    def args(p):
        f=Path('/proc',str(p))
        assert f.stat().st_uid==os.getuid()
        return [s.decode() for s in (f/'cmdline').read_bytes().split(bytes(1))]
    assert str(M/'gate157.py')in args(root)
    man,=[a for a in children(root) if str(M/'pilot160.py')in args(a)]
    expected={r['key']:r for r in read(H/'inputs.json')}
    by={5:[],6:[]}
    for a in sorted(children(man)):
        argv=args(a)
        if str(M/'dense158.py') not in argv or 'shoot'not in argv:continue
        ps=Path('/proc',str(a))
        item,=json.loads(argv[argv.index('shoot')+1])
        assert item==expected[item['key']]
        card=int((ps/'comm').read_text().strip().split('dojo-scope-g')[1])
        by[card].append((a,(ps/'stat').read_text().split()[21],D/(item['key']+'.log')))
    return by
def send(t,sig):
    p,start,_=t
    try:
        if Path('/proc',str(p),'stat').read_text().split()[21]==start:os.kill(p,sig)
    except ProcessLookupError:pass
    except FileNotFoundError:pass
def step(row):
    x=re.findall(rb'step: .{5}(\d+) / 700',row[2].read_bytes())
    return int(x[-1]) if x else 0
def main():
    by=live()
    assert min(map(len,by.values()))==12
    items=[q for c in by.values()for q in c]
    assert all(step(e)>0 for e in items)
    results=[]
    for n in (12,4,1,2):
        paused=[q for c in by.values()for q in c[n:]]
        try:
            for q in paused:send(q,signal.SIGSTOP)
            time.sleep(2.5)
            before=[step(q) for q in items];begin=time.monotonic()
            time.sleep(7)
            after=[step(q) for q in items]
            seconds=time.monotonic()-begin
            out=dict(active=n*2,seconds=seconds,ticks=sum(after)-sum(before),speed=(sum(after)-sum(before))/seconds)
            print(out,flush=True)
            results.append(out)
        finally:
            for q in paused:send(q,signal.SIGCONT)
        write(H/'render-rates.json',results)
if __name__=='__main__' and sys.argv[1]=='start':main()
