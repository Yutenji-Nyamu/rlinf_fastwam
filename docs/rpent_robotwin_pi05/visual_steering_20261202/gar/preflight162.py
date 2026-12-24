from switch155 import M,G,B,write,read
from pathlib import Path
import time,sys,os,subprocess
import recap162,arm159,serve159
from run152 import PY,ENV
from handoff158 import Q,chain
from pack159 import groups
def pilot():
    q=read(Q)
    assert q['cards']==[5,6] and q['stage']=='gar152_train_b'
    ids=chain(q['pid'],[M/'gate157.py'])
    p=arm159.payload()
    assert p==read(M/'queue159.json')['source']
    assert serve159.choose(read(G/'handoff160/decision.json')['trials'])==[(32,12)]
    a=recap162.check()
    done={p.parent.name for p in recap162.D.glob('*/pass.json')}
    a['complete_volumes']=[k for k,v in groups().items() if all(r['key']in done for r in v)]
    a['versioned_files']=len(p)
    a['owner']=ids
    print('audited',a,flush=True)
    for what in ['fixed','expert']:
        subprocess.run([PY,'-Bu',M/'panel150.py','plan',what],env=ENV,cwd=B,check=True,timeout=150)
    a['time']=time.time()
    write(M/'preflight162.json',a)
if __name__=='__main__':pilot()
