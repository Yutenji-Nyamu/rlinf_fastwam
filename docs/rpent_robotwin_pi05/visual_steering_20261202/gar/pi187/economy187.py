"""Cost of an optimizer step, adjacent cache matches and a byte-for-byte CPU gather replay."""
from volumes187 import *
from concurrent.futures import ThreadPoolExecutor
import numpy as np,statistics,ast
def splits():
    v=[]
    for f in sorted(job.glob('launches/*/driver.log')):
        raw=f.read_text(errors='replace')
        d={int(i):[float(t),float(cnt)]for i,t,cnt in re.findall(r'(\d+)/\d+\s+\[.*?time/step=([0-9.e+-]+).*?time/training=([0-9.e+-]+)',raw)}
        if not d:continue
        groups=[ast.literal_eval(k)for k in re.findall(r'checkpoint_timing (\{[^\n]*?\})',raw)]
        ck={}
        for r in groups:
            q=ck.setdefault(r['step'],{})
            for key in ('prepare','fsdp','pack_write','release_sync','publish_sync','elapsed'):
                a=r[key]if key!='elapsed' else sum(r[k]for k in ('prepare','fsdp','pack_write','release_sync','publish_sync'))
                q[key]=max(round(a,3),q.get(key,0))
        steps=sorted(i for i in d if i%500 and i>min(d))
        ts=[d[j][0]for j in steps]
        v.append(dict(first=min(d),last=max(d),normal=len(steps),mean=float(np.mean(ts)),median=float(np.median(ts)),
                      last100=float(np.mean(ts[-100:])),save=ck,first_step=d[min(d)][0],all_logged=sum(r[0]for r in d.values())))
    return v
def intersection():
    prior=None;rows=[]
    for i in range(30):
        folder=J/f'active/64-{i}'
        keys=np.load(folder/'order.npy')
        slots=np.load(folder/'slots.npy')
        assert np.array_equal(slots[keys],np.arange(len(keys)))
        if prior is not None:
            a=np.flatnonzero((prior>=0)&(slots>=0))
            # Multiple aliases for a slot may agree. Require one source for that destination.
            hit=slots[a];x,y=np.unique(hit,return_index=True)
            assert np.array_equal(prior[a[y]][np.searchsorted(x,hit)],prior[a])
            full=np.zeros(len(keys),bool);full[x]=True
            rows.append(dict(to=i+1,total=len(keys),reusable=len(x),intact=int(np.add.reduceat(full,np.arange(0,len(keys),32)).__eq__(32).sum())))
        prior=slots
    return rows
def bench():
    folder=J/'active/64-1';p=read(folder/'lease.json')
    assert p['active'] and p['lo']==4000
    path,dev,node,size=p['data']
    with open(path,'rb')as h:
        st=os.fstat(h.fileno())
        assert st.st_uid==os.getuid() and (st.st_dev,st.st_ino,st.st_size)==(dev,node,size)
        kv=np.memmap(h,mode='r',dtype='u1',shape=(p['slots'],17842176))
    assert Path(p['index'][0]).read_bytes()[::33].count(1)==p['slots']
    ids=np.load(folder/'slots.npy')[np.load(J/'draws64.npy',mmap_mode='r')[64*4016:64*4024]].reshape(-1,32)
    copies=[np.empty((16,kv.shape[1]),np.uint8)for _ in range(3)]
    for dst in copies:dst.fill(0)
    results=[];times=[[],[],[]]
    with ThreadPoolExecutor(max_workers=4)as pool:
        for i,row in enumerate(ids):
            keys=row[i%2::2]
            assert len(keys)==16 and keys.min()>=0
            for j in np.roll(np.arange(3),i):
                def copy(begin):
                    for k in range(begin,16,2**int(j)):np.copyto(copies[j][k],kv[keys[k]])
                t=time.perf_counter()
                if j==0:copy(0)
                else:list(pool.map(copy,range(2**int(j))))
                times[j].append(round(1000*(time.perf_counter()-t),3))
            results.append(all(np.array_equal(copies[0],v) for v in copies[1:]))
            time.sleep(.09)
    return dict(ms=times,median=list(map(statistics.median,times)),equal=sum(results),microbatches=len(results))
def perf():
    s=[json.loads(l) for l in (R/'novel187.log').read_text().splitlines()if l.startswith('{')]
    s=[z for z in s if min(k[1] for k in z['cards'])>48000 and len(z['measured'])==2]
    return dict(samples=len(s),mean_util=np.mean([np.asarray(i['cards'])[:,2]for i in s],0).tolist(),
        peak_mib=np.max([np.asarray(i['cards'])[:,1]for i in s],0).tolist(),
        available_min=min(z['host_avail_gib']for z in s),slow=sum('/data2'+'/'in v for z in s for v in z['measured'].values()),
        teachers=min(v['teacher_maps']for z in s for v in z['measured'].values()))
if __name__=='__main__':
    d=dict(overlap=intersection(),runs=splits(),gather=bench(),resources=perf())
    print(json.dumps(d['resources']))
    print(d['gather']['median'],d['gather']['equal'])
    (R/'economy187.json').write_text(json.dumps(d))
