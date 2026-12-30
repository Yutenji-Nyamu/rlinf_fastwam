"""Second review. Read only the actual new draft and the preceding edit from the same rollout."""
from desktop187 import *
def revise(w,key):
    t=int(key[0]);r=CACHE/'rechecks'/key;r.mkdir(exist_ok=True,parents=True)
    data=get(w,'cpu/'+key+'/view-2.json')
    x=json.loads(data)
    co.advice=advice+'\n'+rules[t]
    path=r/'approval.json'
    if path.exists():a=json.loads(path.read_bytes())
    else:
        a=co.plan(x,r,MODEL)
        a.update(input_sha=hashlib.sha256(data).hexdigest(),prompt_sha=hashlib.sha256(co.advice.encode()).hexdigest())
        put(path,a)
    assert a['input_sha']==hashlib.sha256(data).hexdigest()
    print(key,a['decision'],a['note'],a['edits'],a['seconds'],flush=True)
if __name__=='__main__':
    w=Wire()
    try:
        for key in sys.argv[1:]:revise(w,key)
    finally:w.close()
