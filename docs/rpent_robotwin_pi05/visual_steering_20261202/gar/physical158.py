"""Independent CPU physics check of complete route tapes, including both sides of each branch."""
from plan158 import D,M,F,read,write,commands
import contextlib,io,sys,gc,os,json
import numpy as np
def one(sim,r):
    a=commands(r)
    ep=sim['restore'](r['seed']);task=ep.task
    def state():return np.asarray(ep.env._robot_state(ep.sub)['qpos_target14'],dtype=np.float32).copy()
    buf=[state()]
    for i,v in enumerate(a):
        assert not task.eval_success
        task.take_action(v.copy(),action_type='qpos')
        buf.append(state())
    assert task.eval_success and task.take_action_cnt==r['n']
    for _ in range(200):task.scene.step()
    assert task.check_success()
    buf=np.array(buf)
    with np.load(F/(r['group']+'.npz'))as z:
        t=r['anchor']
        assert np.array_equal(buf[t],z['state'])
        if r['branch']==.5:
            assert np.array_equal(buf,np.load(M/'interval157'/(r['group']+'-0.5.npy')))
        else:
            y=z['actions'][int(r['branch'])]
            assert np.array_equal(buf[t+1:t+1+len(y)],y)
    return buf
OUT=D/'state'
def collect():
    items=read(D/'plan.json')
    stats={}
    for r in items:
        p=OUT/(r['key']+'.npy')
        q=np.load(p)
        assert len(q)==r['n']+1 and np.isfinite(q).all()
        row=stats.setdefault(r.get('stage',r['style']),[0,0,0])
        row[0]+=1;row[1]+=r['n'];row[2]+=r.get('stop',r['n'])-r.get('cut',0)
    print('verified',stats,flush=True)
    write(M/'states158.json',stats)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if sys.argv[1]in ('start','check'):
        from profile156 import worker
        worker('physical158.py',collect,10)
    else:
        from cabinet_preview75 import api
        sim=api()
        for r in read(D/'plan.json')[int(sys.argv[2])::int(sys.argv[3])]:
            dest=OUT/(r['key']+'.npy')
            if dest.exists():continue
            if r['style']=='follow':
                with contextlib.redirect_stdout(io.StringIO()):q=one(sim,r)
            else:q=np.load(M/'frames155'/(r['key']+'-q.npy'))
            with dest.with_suffix('.tmp').open('wb')as f:np.save(f,q)
            dest.with_suffix('.tmp').replace(dest)
            print(r['key'],len(q),flush=True)
            gc.collect()
        os._exit(0)
