"""Check every bypass against the archived controller, and independently rerun it from RGB."""
from offline178 import *
from equiv177 import module,branch

def verify(tag,name,finder):
    controller=module(M.parent/'eval174ext/verify148.py','regression').Controller50
    q,l,xy,o,w,mass,z=read_batch(tag)
    skip=check(q,l,xy,o,w,mass,z[:,9]=='1')
    pos=0
    reasons=collections.Counter()
    timings=[]
    for step,ch,f in series(tag,M.parent/name):
        cam=reset=None
        for row in map(json.loads,f.read_text().splitlines()):
            if (row['attempts'] and row['attempts'][0]['mode']=='fresh') or row['decision']['route']=='reacquire':continue
            i=pos;pos+=1
            assert [str(row['seed']),str(row['start']),step,ch]==z[i,:4].tolist()
            if not skip[i]:continue
            reasons[row['decision']['route']]+=1
            before=branch(row,q[i,1:],controller,False)
            assert branch(row,q[i,1:],controller,True)==before
            if reset is None:
                cam=json.loads((f.parent/'initial.json').read_bytes())['camera']
                with np.load(f.parent/'input-0000.npz')as r:reset=r['head']
            with np.load(f.parent/('input-%04d.npz'%row['start']))as r:
                head=r['head'];wrist=r['wrists'][0];state=r['state'];plan=r['actions']
            assert np.array_equal(plan,q[i,1:]) and np.array_equal(q[i,0],state)
            t=time.perf_counter()
            result=route(reset,head,wrist,cam,finder,state,plan,bool(row.get('lift_check')))
            timings.append((time.perf_counter()-t)*1000)
            assert result=='direct',(tag,i,result)
    assert len(timings)==skip.sum() and pos==len(q)
    return dict(checked=len(timings),different=0,prior_routes=dict(reasons),rgb_ms_p50_p95=np.percentile(timings,[50,95]).round(3).tolist())
if __name__=='__main__':
    os.nice(15)
    ok={}
    finder=calibrate()
    for tag,name in SOURCES+EXTRA:
        ok[tag]=verify(tag,name,finder)
        print(tag,ok[tag],flush=True)
        (V/'controller178.json').write_text(json.dumps(ok))
