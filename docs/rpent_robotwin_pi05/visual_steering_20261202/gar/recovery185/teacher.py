"""Fallback geometric teachers. Keep the failed commands intact up to cut."""
from rebuild import *
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

def warp(arm,raw,start,hold,end,delta):
    """Translate a contact segment while leaving the shared handoff unchanged."""
    x=raw.copy()
    knots=np.unique(np.r_[start,hold,end,np.arange(max(1,start),min(end+1,len(raw)),4)])
    knots=knots[(knots<len(raw))&(knots>=0)]
    shifts=[]
    for k in knots:
        gain=ramp((k-start)/max(1,hold-start))
        if end<len(raw):gain*=1-ramp((k-hold-30)/max(1,end-hold-30))
        if gain<=1e-8:shifts.append(np.zeros(6))
        else:shifts.append(lift(arm,raw[k],delta*gain)-raw[k])
    x+=np.stack([np.interp(np.arange(len(raw)),knots,col) for col in np.array(shifts).T],1)
    return x

def experts(t):
    library=[]
    for i in range(50):
        directory=A/'normal'/str(t)/str(i)
        path=directory/'base.npz'
        if not path.exists():continue
        m=read(directory/'meta.json')
        with np.load(path)as y:
            library.append((m,y['act'].astype(float),y['w'][0]))
    return library

def handover(a,w,row,arms):
    # Keep the expert's stable two-handed transfer. Localize the endpoints
    # to the measured block and pad of the failed episode.
    templates=experts(1)
    rank=lambda rr: np.linalg.norm(rr[2][0]-w[0,0])+.35*np.linalg.norm(rr[2][1]-w[0,1])
    for r,cmd,origin in sorted(templates,key=rank)[:4]:
        span=r['runs']; pick=span[0][0][0]-1; release=span[1][-1][0]-1
        cut=max(10,min(24,pick-28))
        if np.max(abs(w[cut,:2]-w[0,:2]))>.001:continue
        v=cmd.copy()
        try:
            diff=w[0,:2]-origin[:2]
            if np.linalg.norm(diff[0])>.001:v[:,:6]=warp(arms[0],v[:,:6],cut,pick-8,pick+68,diff[0])
            if np.linalg.norm(diff[1])>.012:v[:,7:13]=warp(arms[1],v[:,7:13],release-52,release-8,len(v),diff[1])
        except ValueError:continue
        v[:cut]=a[:cut]
        blend=ramp(np.arange(1,19)/18)[:,None]
        v[cut:cut+18]=v[cut:cut+18]*blend+a[cut:cut+18]*(1.-blend)
        if np.max(np.abs(np.diff(v[:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)))>.26:continue
        yield 'expert_retarget',r['seed'],cut,v

def drawer(a,w,row,arms):
    from planner119 import Arm as DrawerArm
    from route141_replay import recover
    sim=SIM;cal=read(G/'eval182ext/calibration119.json')
    t=int(np.argmax(w[:,0,2]>.87))
    times=[(max(20,t+25),'place'),(max(25,row['closes'][0]-15),'prevent')]
    for cut,tag in times:
        for axis in ['x','y']:
            ep=sim['restore'](row['seed']);task=ep.task
            origin=sim['points'](task).copy()
            for c in a[:cut]:task.take_action(np.array(c,dtype=float),action_type='qpos')
            actions=[]
            original=task.take_action
            def capture(q,*args,**kw):
                actions.append(q.copy())
                return original(q,*args,**kw)
            task.take_action=capture
            ticket=dict(cut=cut,first=cut,route=tag,reason='geometry')
            try:
                recover(ep,sim,DrawerArm(task.robot,'left'),origin,ticket,cal,a[cut:],axis,True)
            except ValueError:pass
            if actions and task.eval_success:
                yield 'drawer_'+tag,axis,cut,np.concatenate((a[:cut],np.array(actions)))

def scan(a,w,row,arms):
    # Match which hand holds the scanner, and warp both pre-grasp endpoints.
    # The central relative scan pose is preserved.
    scanner=int(w[0,0,0]>0)
    def rank(rr):
        origin=rr[2]
        mismatch=(int(origin[0,0]>0)!=scanner)
        return 100*mismatch+np.linalg.norm(origin[:2]-w[0,:2])
    for r,raw,origin in sorted(experts(4),key=rank)[:4]:
        if int(origin[0,0]>0)!=scanner:continue
        v=raw.copy()
        cut=16
        try:
            for obj,side in [(0,scanner),(1,1-scanner)]:
                col=slice(7*side,7*side+6)
                pick=r['runs'][side][0][0]-1
                diff=w[0,obj]-origin[obj]
                v[:,col]=warp(arms[side],v[:,col],cut,pick-5,pick+60,diff)
        except ValueError:continue
        v[:cut]=a[:cut]
        blend=ramp(np.arange(1,17)/16)[:,None]
        v[cut:cut+16]=v[cut:cut+16]*blend+a[cut:cut+16]*(1.-blend)
        if np.max(np.abs(np.diff(v[:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)))>.26:continue
        yield 'scan_retarget',r['seed'],cut,np.vstack([v,np.tile(v[-1],(8,1))])

def retry(row):
    t,s,key=row['t'],row['seed'],row['key']
    dest=OUT/'candidate';path=dest/(key+'.json')
    if not path.is_file():return
    result=read(path)
    if result['row'] or result.get('retried'):return
    a,q,w=tape(t,s);entry=bank(t)['by_seed'][str(s)]
    ep=make(t,s,entry['episode_info'])
    try:arms=[Arm(ep.task.robot,side) for side in ['left','right']]
    finally:close(ep)
    if t==1:choices=handover(a,w,row,arms)
    elif t==0:choices=drawer(a,w,row,arms)
    elif t==4:choices=scan(a,w,row,arms)
    else:return
    for mode,param,cut,cmd in choices:
        assert cut>0 and np.array_equal(a[:cut],cmd[:cut])
        r,tr,_=replay(t,s,entry,cmd,cut,w)
        result['tries'].append(dict(mode=mode,param=param,cut=cut,**r))
        print('trial',key,result['tries'][-1],file=sys.__stdout__,flush=True)
        if r['error']>1e-5:break
        if not r['ok'] or not r['stable'] or r['n']<=cut:continue
        tmp=dest/(key+'.tmp.npz');np.savez_compressed(tmp,**tr);tmp.replace(dest/(key+'.npz'))
        n=r['n']
        result['row']=dict(key=key,t=t,seed=s,episode=s,task=tasks[t],style='recovery',mode=mode,cut=cut,n=n,stop=n,
                   events=events(tr['q'],t),control=digest(tr['act']),text=entry['text'],params=entry['episode_info'],
                   valid=True,success=True,stable=True,info_ok=True,trigger=row['mode'],ref=param)
        break
    write(path,dict(result,retried=True))
def main(k,n):
    os.nice(10)
    from sim_cpu79 import prepare_physics
    global SIM
    prepare_physics();SIM=init()
    rows=read(OUT/'fail.json')['rows']
    targets=(0,) if '--drawer'in sys.argv else (4,) if '--scan'in sys.argv else (0,1,4)
    waiting=[r for r in rows if r['t'] in targets][k::n]
    deadline=time.monotonic()+720
    while waiting and time.monotonic()<deadline:
        for row in list(waiting):
            if (OUT/'hold').exists():return
            if not (OUT/'candidate'/(row['key']+'.json')).is_file():continue
            try:
                with open(os.devnull,'w')as f,contextlib.redirect_stdout(f):retry(row)
            except Exception:traceback.print_exc()
            waiting.remove(row)
        if waiting:time.sleep(3)
    print('completed',k,flush=True)
if __name__=='__main__':
    try:main(int(sys.argv[1]),int(sys.argv[2]));os._exit(0)
    except BaseException:traceback.print_exc();os._exit(1)
