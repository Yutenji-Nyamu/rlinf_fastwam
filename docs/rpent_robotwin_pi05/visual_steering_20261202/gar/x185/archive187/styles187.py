"""Fixed 48-scene comparison. Audit existing same-model receipts before requesting new work."""
from pathlib import Path
import hashlib,json,sys
from collections import Counter
from unittest.mock import patch
U=Path(__file__).resolve().parent;M=U.parent;H=M.parent/'handoff182'
A=M/'five182'
sys.path.insert(0,str(A))
read=lambda p:json.loads(p.read_bytes())
X=H/'poolplus186/full/x186/eval/step-050000/scores/reactive'
PI=H/'joint/scores/180000'
DEST=H/'astra187/style-180000'
expected=dict(pi='c2d99248a76653a7852ce88008757ca48e0f73ee5362eff279f8d5fb1964e27e',x='d5fcac4287d8b7639108054dfb09bb6bf02a4a6a9323f56265034c53f88400c1')
panel=read(U/'style48.json')
def bank(t):
    source=read(A/'halfseeds182.json')[t]
    z=[s['seed']for s in panel if s['t']==t]
    assert len(set(z))==len(z)==[10,10,10,9,9][t] and set(z)<=set(source['seeds'])
    assert all(s['task']==source['task']for s in panel if s['t']==t)
    return z
def audit():
    stats={}
    for name,folder in [('pi',PI),('x',X)]:
        counts={};missing=[]
        for ch in (5,6,7,8):
            n=success=0
            for t in range(5):
                for seed in bank(t):
                    key=f'{t}/{ch}/{seed}/result.json'
                    record=folder/key
                    if not record.is_file()and name=='pi'and ch!=5:record=DEST/key
                    if not record.is_file():
                        assert ch!=5
                        missing.append([t,ch,seed]);continue
                    obj=read(record)
                    assert (obj['seed'],obj['channel'],obj['checkpoint'])==(seed,ch,expected[name])
                    assert obj['complete']
                    n+=1;success+=int(obj['success'])
            counts[ch]=dict(available=n,success=success)
        stats[name]=dict(counts=counts,missing=len(missing),jobs=missing)
    return stats
def run():
    import eval182 as ev
    import half182 as mid
    ck=ev.JOBS/'gar182-five/checkpoints/global_step_180000'
    assert ev.CARDS==(5,6) and ev.revision(ck)==expected['pi']
    ev.idle()
    subset=[dict(o,seeds=bank(t))for t,o in enumerate(mid.PANEL)]
    DEST.mkdir(exist_ok=True)
    with patch.object(ev,'Q',DEST/'wave.json'),patch.object(mid,'PANEL',subset),ev.servers(DEST,ck,expected['pi'],12)as pool:
        for t,r in enumerate(subset):
            with mid.match(t,mid.OFFICIAL/r['task']/'bank.json'):
                ev.group(DEST,t,[6,7,8],pool,24,expected['pi'],size=len(r['seeds']))
if __name__=='__main__':
    assert sys.argv[1:]in (['audit'],['run'])
    if sys.argv[1]=='run':
        import fcntl
        with (M/'xlong186/extend.lock').open('a+')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
    a=audit()
    for key,r in a.items():print(key,r['counts'],r['missing'])
    (U/'styles187.json').write_text(json.dumps(a,indent=1)+'\n')
