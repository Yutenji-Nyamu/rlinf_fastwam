"""Low-overhead sampler of the current trial's worker waits only."""
from pathlib import Path
from collections import Counter
from switch155 import M,G,S,write
import os,time
X=S/'throughput157/w24'
def members():
    for f in Path('/proc').iterdir():
        if not f.name.isdigit():continue
        try:
            if f.stat().st_uid!=os.getuid():continue
            args=(f/'cmdline').read_bytes().split(b'\0')
            if os.fsencode(X)in args and b'worker'in args and any(s.endswith(b'group141.py')for s in args):
                yield f
        except OSError:pass
def main():
    lanes=list(members())
    print(len(lanes),flush=True)
    rows=[]
    for k in range(500):
        if not lanes or (G/'handoff157/resume.json').exists():break
        states=Counter()
        for f in lanes.copy():
            try:
                name=(f/'wchan').read_text().strip()
                states[name or '-']+=1
            except OSError:lanes.remove(f)
        rows.append([int(time.time()),len(list(X.glob('rollouts/*/formal/A/seed-*/group141.json'))),dict(states)])
        if k%10==0:write(M/'waits157.json',rows)
        time.sleep(2)
    write(M/'waits157.json',rows)
if __name__=='__main__':main()
