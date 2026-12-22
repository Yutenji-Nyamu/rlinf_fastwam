"""Called after the A matrix succeeds, before the B training process is launched."""
import json,os,sys,subprocess,time,traceback
from pathlib import Path
H=Path(__file__).resolve().parent
G=H.parent
B=G.parents[2]
sys.path.insert(0,str(B/'ops'))
from gar_priority117 import read,save,STATE,ENV,PY
def ledger(stage,**items):
    save(H/'panel150.json',dict(stage=stage,updated=time.time(),**items))
def main():
    initial=read(STATE/'queue.json')
    assert initial['stage']=='gar149_eval_a' and initial['cards']==[5,6]
    assert initial['pid']==int(sys.argv[1])
    assert read(G/'one-selection149a'/'overall.json')['episodes']==3648
    ready=read(H/'panel150.json')
    assert ready['stage']=='queued' and ready['pid']==initial['pid']
    results={}
    for which,k in [('fixed',4),('expert',3)]:
        assert read(STATE/'queue.json')==initial
        current=dict(initial,stage='gar150_'+which,groups=k,episodes=192*k,
                     candidates=[48000 if which=='fixed' else 50000],time=time.time())
        ledger('running',arm=which,done=results)
        save(STATE/'queue.json',current)
        try:
            command=[PY,'-Bu',H/'panel150.py','start',which]
            proc=subprocess.run(command,cwd=B,env=ENV)
            results[which]=dict(returncode=proc.returncode)
            if proc.returncode==0:
                report=read(G/('one-selection150'+which)/'overall.json')
                results[which]['success']=[r['success']for r in report['rows']]
        except Exception as e:
            traceback.print_exc()
            results[which]=dict(error=type(e).__name__)
        finally:
            if read(STATE/'queue.json')==current:save(STATE/'queue.json',initial)
    ok=all('success'in r for r in results.values())
    ledger('done' if ok else 'check',done=results)
    if not ok:raise RuntimeError('Inspect supplement; original queue continues')
if __name__=='__main__':main()
