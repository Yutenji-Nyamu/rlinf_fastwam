"""Read-only sampling of two-card steady-state capture without running extra rendering worlds."""
from plan158 import D,M,G,read,write
from switch155 import sample
from pathlib import Path
import collections,time,re,statistics as st
from rates164 import metrics
from identical164 import busy
def current():
    files=[p for p in (G/'handoff162').glob('*.log')if time.time()-p.stat().st_mtime<22]
    return {x.stem:len(re.findall(r'\x1b\[92m\d+ / 700',x.read_text(errors='ignore')))for x in files}
if __name__=='__main__':
    lines=[]
    active=busy()
    before=current()
    assert read(G.parents[1]/'queue.json')['stage']=='gar159_capture_resume'
    for i in range(41):
        if i:time.sleep(2)
        lines.append(sample())
    after=current()
    elapsed=lines[-1][0]-lines[0][0]
    if active!=busy()or sorted(before)!=sorted(after)or len(before)!=8:
        print('mixed sample',before,after)
    else:
        counts=[after[k]-before[k]for k in sorted(before)]
        v=dict(steps=counts,seconds=round(elapsed,3),ticks_s=round(sum(counts)/elapsed,4),**metrics(lines))
        print(v)
        write(M/'active164.json',v)
