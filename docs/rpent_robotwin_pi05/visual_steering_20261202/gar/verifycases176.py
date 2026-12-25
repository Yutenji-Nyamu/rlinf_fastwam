"""Replay actual decision traces with the recorded metrics. No simulation or inference is performed."""
import sys,io,json,importlib.util,collections
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
M=Path(__file__).resolve().parent
G=M.parent;O=M/'round176'
sys.path.insert(0,str(G/'eval174ext'))
from react_eval142 import plan_of
def module(path,tag):
    spec=importlib.util.spec_from_file_location(tag,path)
    v=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    return v
class Sink:
    def __truediv__(self,_):return self
    def open(self,*args):return self
    def __enter__(self):self.raw='';return self
    def __exit__(self,*args):pass
    def write(self,s):self.raw+=s
def replay(row,ctor,w):
    d=row['decision']
    entries=row['attempts']
    sink=Sink()
    calls=[]
    def predict(packed):
        req=packed['_collection_request']
        q=np.ones((w,14))
        i[0]+=1
        a=entries[i[0]]
        assert req['gar']['goals']==a['goals']
        if a.get('skipped_physics'):q[11,6]=a['metrics']['open12']
        return dict(action=q,request=req)
    i=[0]
    def query(x,inspect_only):
        calls.append((inspect_only,len(x)))
        if inspect_only=='observed':return row['lift_check']
        if inspect_only=='retry':return dict(decision=d,goals=d['goals'])
        return entries[i[0]]['metrics']
    engine=SimpleNamespace(plan=lambda a,budget:[d],_query=query)
    ep=SimpleNamespace(seed=row['seed'],policy=SimpleNamespace(predict=predict),out=sink)
    c=ctor(ep,engine)
    c.channel=5
    c.begin=row['start']
    if entries and entries[0]['mode']=='fresh':c.ready=d
    if row.get('lift_check'):c.recheck=c.begin
    req=dict(call=row['call'],noise_seed=row['noise'],gar=plan_of('proposal'))
    choice=c.consider(req,{},None,np.zeros((w,14)))
    return sink.raw,c.recheck,c.after_clear,c.until,choice[0],calls
def test(impl):
    original=module(G/'eval155ext/verify148.py','old50')
    wide=module(O/'original100.py' if (O/'original100.py').exists() else G/'eval174ext/verify148.py','old100')
    tally=collections.Counter()
    h=G/'handoff170/style-selection159'
    with patch.object(np,'save',lambda *args:None):
        for s in json.loads((h/'selected152.json').read_bytes()):
            for f in (h/'rollouts'/s['label']/'formal/A').glob('seed-*/reaction.jsonl'):
                tally['episodes']+=1
                for ln in f.read_text().splitlines():
                    row=json.loads(ln)
                    for w,old,new in [(50,original.Controller,impl.Controller50),(100,wide.Controller,impl.Controller)]:
                        a=replay(row,old,w)
                        b=replay(row,new,w)
                        assert a==b,(w,row['seed'],row['start'])
                        if w==50:
                            r=json.loads(a[0])
                            assert r['outcome']==row['outcome'] and r['stop']==row['stop']
                            assert r['executed_goals']==row['executed_goals']
                            assert r['attempts']==row['attempts']
                        tally['matches_'+str(w)]+=1
                    tally['candidates']+=max(0,len(row['attempts'])-1)
                    tally['skips']+=sum(bool(at.get('skipped_physics'))for at in row['attempts'])
    assert tally['episodes']==3648 and tally['matches_50']==tally['matches_100']==24047
    print(json.dumps(tally))
if __name__=='__main__':test(module(Path(sys.argv[1]) if len(sys.argv)>1 else M/'verify176.py','new'))
