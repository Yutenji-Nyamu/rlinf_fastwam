"""Replay the native run's issued command stream with both observation schedules."""
import rendercheck192 as rc
from rendercheck192 import n,np,Path,sys,time,ThreadPoolExecutor,os
from early189 import h,idle

def replay(card,t,seed):
    base=rc.root.parent/'compact'/f'{card}-0'
    tape=base/'arrays.npz'
    assert len(np.load(tape)['inputs'])==60
    for fast in (card==6,card==5):
        rc.variant(card,t,seed,fast,tape)
    if sys.argv[1]=='check':return
    ok=rc.compare(card,t,seed)
    original=np.load(tape)
    new=rc.root/f'{card}-0'
    a=np.load(new/'arrays.npz')
    match={k:np.array_equal(a[k],original[k])for k in ('inputs','traj')}
    frames=n.read(new/'timing.json')['frames']
    match['views']=frames==n.read(base/'timing.json')['frames']
    match['changed']=len({tuple(k)for k in frames})>=4
    d=n.read(new/'compare.json')
    n.save(new/'compare.json',dict(d,native=match))
    print('replay',card,ok,match,flush=True)
    return ok and all(match.values())

if __name__=='__main__':
    live=len(sys.argv)>2 and sys.argv[2]=='tools'
    rc.root=rc.root.parent/('toolcheck' if live else 'fixed')
    rc.f.check()
    assert sys.argv[1]in ('test','check')
    if sys.argv[1]=='test':
        assert h.curr()['name']==('pi187_speed192' if live else 'pi187_astra_dev192') and h.owner()
        assert h.read(h.CK/'retention118.json')['latest']==(int(sys.argv[3]) if live else 115500)
        idle()
    with ThreadPoolExecutor(2)as pool:
        checks=[pool.submit(replay,*args)for args in rc.cases]
        flags=[f.result() for f in checks]
    if sys.argv[1]=='test':
        assert all(flags)
        n.save(rc.root/'validated.json',dict(cases=rc.cases,strict=flags,at=time.time()))
    print('fixed observation comparison',sys.argv[1],flush=True)
