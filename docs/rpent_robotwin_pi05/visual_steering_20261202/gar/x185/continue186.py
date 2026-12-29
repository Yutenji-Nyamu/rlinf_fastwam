"""Resume the native panel immediately using the same deployment, bank, services and receipts."""
from pathlib import Path
import sys,time
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parent/'native186'))
import native_panel186 as n
import inspect
from dispatch186 import guard,Z,read

def run():
    st=read(Z/'lease.json')
    guard(st)
    n.w.idle()
    cap=read(n.O/'capacity.json')
    assert cap['lanes'] in (4,12,24) and max(cap['peak'])<79700
    src=inspect.getsource(n.panel)
    timer="                if t<4 and time.monotonic()-t0>1500:\n                    return 'yield'"
    assert src.count(timer)==src.count('lanes=0')==1
    src=src.replace(timer,'').replace('lanes=0','lanes='+str(cap['lanes']))
    ns=dict(vars(n))
    exec(compile(src,'<continuous-panel>','exec'),ns)
    assert ns['panel']()=='complete'
    n.w.idle()
    print(time.ctime(),read(n.O/'done.json'),flush=True)


if __name__=='__main__':run()
