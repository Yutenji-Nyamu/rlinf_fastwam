"""One isolated spool, shared by the two cards. Reuse the standard review model and storage."""
from pathlib import Path
import sys,os,json,types,copy,hashlib
import purepc188 as pc
import lesson189 as notes
r=pc.relay
def decide(x,folder,t):
    import reviewlimit187
    reviewlimit187.decision=notes.rules
    schema=copy.deepcopy(r.schema)
    schema['properties']['decision']['enum']+=['pick','direct']
    for name,high in [('draft',x['budget']['block_call']-1),('until',160)]:
        schema['properties'][name]=dict(type='integer',minimum=0,maximum=max(1,high))
        schema['required'].append(name)
    x['plan']+='\n本题要点。'+notes.tasknotes(t)
    fn=types.FunctionType(r.ask.__code__,dict(r.__dict__,schema=schema))
    return fn(x,folder,t)
def send(w,marker,file,prefix,side,mode):
    t,s,h=marker.fullmatch(file).groups()
    folder=r.CACHE/'learn188'/f'{t}-{s}'/h
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/'result.json'
    if not dest.exists():
        raw=r.get(w,prefix+file)
        assert hashlib.sha256(raw).hexdigest()==h
        x=json.loads(raw)
        assert x['kind']=='learn188' and x['protocol']=='budget10'
        y=decide(x,folder,int(t))
        y['input_sha']=h
        r.put(dest,y)
    result=json.loads(dest.read_bytes())
    assert result['input_sha']==h
    r.transmit(w,prefix+file[:-5]+'answer',result)
    print(t,s,h[:9],result['decision'],result['until'],flush=True)
if __name__=='__main__':
    os.environ['GAR187_REVIEWS']='16'
    assert sys.argv[1] in ('serve','serve-main')
    r.EXCHANGE='learn188' if sys.argv[1]=='serve' else 'round10pi'
    r.send_one=send
    r.serve('pi','v2')
