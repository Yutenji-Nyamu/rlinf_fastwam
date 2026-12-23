"""Read back all live entry files and run the official CPU worker at both sites."""
from concurrent.futures import ThreadPoolExecutor
import sys,time,hashlib
import wire156 as ipc
from switch155 import G,M,W,read,write

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def verify_live():
    installed=read(M/'installed156.json')
    dispatch=read(W/'dispatch.json')['source']
    future=read(W/'future.json')['source']
    sites=[G/n for n in ('eval155ext','eval155')]
    for folder in sites:
        assert [sha(folder/k)for k in ('reactive142.py','fast156.py')]==installed['files'][folder.name]
        assert sha(folder/'eval142.py')==dispatch[folder.name]
        assert all(sha(folder/f)==future['eval155ext/'+f] for f in ('rules155.py','verify148.py'))
    inputs=list(ipc.cases())
    ids=[0,1,2,3,4,5,12,13,14,15]
    inputs=[inputs[i] for i in ids]
    ipc.cases=lambda:inputs
    ref=read(M/'wire156.json')['rows']
    with ThreadPoolExecutor(2)as pool:
        docs={}
        for d,rows in zip(sites,pool.map(ipc.trial,sites)):
            assert len(rows)==len(ids)
            assert all(row['digest']==ref[i]['digest'] for row,i in zip(rows,ids))
            docs[d.name]=dict(requests=len(rows),match=True,labels=[r['label'] for r in rows])
    out=dict(time=time.strftime('%F %T'),commands=docs,indices=ids)
    print(out,flush=True)
    write(M/'live156.json',out)

if __name__=='__main__':verify_live()
