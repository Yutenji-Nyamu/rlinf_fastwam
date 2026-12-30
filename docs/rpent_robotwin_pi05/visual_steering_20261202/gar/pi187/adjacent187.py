"""Read only. Verify the actual adjacent-cache overlap including slots shared by multiple instructions."""
from maskcheck187 import *
PRE=T/'kv-3-4.jsonl'
OUT=T/'adjacent187.json'
def first():
    path,a=paths(J,2)
    nxt,b=paths(J,3)
    slots=np.load(path/'slots.npy')
    dest=np.load(nxt/'slots.npy')
    cross=np.flatnonzero((slots>=0)&(dest>=0))
    to,idx=np.unique(dest[cross],return_index=True)
    frm=cross[idx]
    assert np.array_equal(slots[frm][np.searchsorted(to,dest[cross])],slots[cross])
    mask=source_data(D)
    v=views(path)
    ok=0;missing=0;alias=0;failed=[]
    t=time.time()
    with PRE.open('x')as f:
        for i in np.argsort(slots[frm]):
            left=int(slots[frm[i]]);right=int(to[i])
            key=int(b[right]) if slots[b[right]]==left else int(frm[i])
            if key<33540:missing+=1;continue
            n,ta,tb=mask(key,left,right)
            if v[0][left,1:].tobytes().hex()!=ta:
                failed.append([left,right]);continue
            sha=measure(v,left,n,ta)
            alias+=int(a[left]!=b[right])
            print(json.dumps(dict(slot=right,key=int(b[right]),n=n,tag=tb,sha=sha)),file=f)
            ok+=1
            if ok%500==0:f.flush();print(ok,round(time.time()-t),flush=True)
    summary=dict(eligible=len(to),read=ok,base=missing,tag_error=len(failed),alias=alias,seconds=time.time()-t)
    PRE.with_suffix('.json').write_text(json.dumps(summary))
    print(summary,flush=True)
def second():
    first=read(PRE.with_suffix('.json'))
    path,b=paths(J,3)
    v=views(path)
    items=sorted([json.loads(k)for k in PRE.read_text().splitlines()],key=lambda r:r['slot'])
    assert len(items)==first['read']
    t=time.time()
    data=dict(used=0,padding=0,image=0,both=0,full=0,bad_tag=0)
    for row in items:
        dest=row['slot']
        assert b[dest]==row['key']
        if v[0][dest,1:].tobytes().hex()!=row['tag']:
            data['bad_tag']+=1;continue
        now=measure(v,dest,row['n'],row['tag'])
        equal={key:now[key]==row['sha'][key]for key in now}
        for key in equal:data[key]+=int(equal[key])
        data['both']+=int(equal['used'] and equal['image'])
        data['full']+=int(all(equal.values()))
    out=dict(source_part=3,target_part=4,source=first,matching=data,seconds=time.time()-t)
    OUT.write_text(json.dumps(out))
    print(out,flush=True)
def wait():
    end=time.time()+7200
    while time.time()<end:
        f=read(F/'foreground.json')
        if f.get('part')==3 and f.get('phase')=='run' and PRE.with_suffix('.json').exists():return second()
        time.sleep(6)
    raise TimeoutError()
if __name__=='__main__':
    if sys.argv[1]=='first':first()
    else:wait()
