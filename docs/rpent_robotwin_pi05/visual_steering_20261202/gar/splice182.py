"""Re-target a complete successful bimanual sequence at a real, pre-contact policy failure."""
from recovery182 import *
from functools import lru_cache
@lru_cache(100)
def template(t,j):
    d=root(t,j)
    return read(d/'meta.json'),dict(np.load(d/'base.npz'))
def delta_to_template(t,i,f,target):
    meta,z=template(t,i)
    g=z['w'][0,:-2]
    same_hand=t!=2 or (target[0,0]>0)==(g[0,0]>0)
    if not same_hand:return np.inf
    match=sum(.016 for k,v in meta['params'].items() if f['params'].get(k)!=v)
    return float(np.linalg.norm(target-g)+match)
def pivot(t,origin,runs,hand,elapsed,delta):
    at=lambda x,y:ramp((elapsed-x)/max(1,y-x))
    l=(0 if len(runs[0])==2 else 1) if t==2 else 0
    if t==4:
        pick=runs[hand][0][0]
        lifted=runs[hand][0][1]+8
        return delta[hand if origin==0 else 1-hand]*(at(0,pick-17)-at(lifted,lifted+38))
    if t==1 and hand==1:
        # Keep the transfer point fixed. Transport to the actual pad.
        release=runs[1][1][0]
        return delta[1]*at(release-49,release-12)
    if t==2 and hand!=l:
        grasp=runs[hand][0][0]
        return delta[1]*at(grasp-48,grasp-10)
    first=runs[hand][0][0]
    raised=runs[hand][0][1]+(21 if t==1 else 9)
    move=runs[hand][1][0]-15 if t!=1 else raised+37
    pick=delta[hand if t==3 else 0]*at(1,first-18)
    goal=np.zeros(3) if t==1 else delta[-1]
    return pick+(goal-pick)*at(raised,move)
def adjusted(t,i,meta,arms,target):
    anchor,s=template(t,i);offset=target-s['w'][0,:-2]
    src=s['act'];new=src.copy()
    for hand in (0,1):
        col=slice(hand*7,hand*7+6)
        knots=np.unique(np.clip(np.r_[np.arange(0,len(src),8),len(src)-1,
                [i for a,b,d in anchor['runs'][hand]for i in (a-3,a,b,b+12)]],0,len(src)-1)).astype(int)
        shifts=[]
        for a in knots:
            change=pivot(t,int(s['w'][0,0,0]>0.),anchor['runs'],hand,a,offset)
            if np.linalg.norm(change)<.0003:shifts.append(np.zeros(6))
            else:
                x=src[a,col]
                shifts.append(lift(arms[hand],x,change)-x)
        new[:,col]+=np.stack([np.interp(np.arange(len(src)),knots,v)for v in np.array(shifts).T],1)
    return new
def fix(t,i,arms,sources):
    dst=A/'splices'/f'{t}-{i}.json'
    arrived=A/'field'/dst.name
    if dst.exists()or(arrived.exists()and read(arrived)['row']):return
    meta,act,state,w,extra=touch(t,i)
    target=w[0,:-2]
    count=1 if t<3 else 2
    onset=np.flatnonzero(np.linalg.norm(w[:100,:count]-target[:count],axis=-1).max(1)>.003)
    cut=max(8,min(32, int(onset[0])-13 if len(onset)else 30))
    if (np.abs(w[cut,:count]-target[:count])>.004).any():return
    ranked=sorted(sources,key=lambda j:delta_to_template(t,j,meta,target))
    tries=[]
    for j in ranked[:6]:
        try:next_act=adjusted(t,j,meta,arms,target)
        except ValueError:
            tries.append(dict(source=j,reason='outside_reach'));continue
        # Resume before first grasp, at an approach state near the current joint pose.
        start=min(range(12,33),key=lambda a:np.linalg.norm(next_act[a]-act[cut-1]))
        duration=max(12,int(np.ceil(abs(next_act[start]-act[cut-1]).max()/.038)))
        cmd=np.vstack([act[:cut],bridge(act[cut-1],next_act[start],duration),next_act[start+1:]])
        with open(os.devnull,'w')as null, contextlib.redirect_stdout(null):
            rec,z=play(t,i,cmd,meta)
        assert np.max(abs(z['w'][:cut+1]-w[:cut+1]))<1e-5
        okay=bool(rec['success']and rec['stable']and rec['info_ok']and rec['n']<=len(act))
        tries.append(dict(source=j,success=rec['success'],stable=rec['stable'],n=rec['n']))
        if not okay:continue
        key=f'approach-{t}-{i}'
        np.savez_compressed(C/(key+'.npz'),**z)
        rec.update(key=key,task=tasks[t],cut=cut,episode=i,text=meta['text'],mode='approach_repair',tag='approach',teacher=j,
            style='recovery',control=hashlib.sha256(z['act'].tobytes()).hexdigest(),stop=rec['n'],valid=True,events=events(z['q'],t),
            trigger=meta['record']['outcome'])
        write(dst,dict(row=rec,tries=tries))
        print('restore',t,i,cut,rec['n'],j,len(tries),flush=True)
        return
    write(dst,dict(row=None,tries=tries))
    print('unresolved',t,i,len(tries),flush=True)
def main():
    os.nice(8)
    init()
    t,k,n=map(int,sys.argv[1:4])
    src=[j for j in range(50)if read(root(t,j)/'test.json')['stable']and read(root(t,j)/'test.json')['success']]
    ep=make(t,read(root(t,0)/'meta.json')['seed'],read(root(t,0)/'meta.json')['params'])
    arms=[Arm(ep.task.robot,side)for side in ['left','right']]
    close(ep)
    data=read(A/'history182.json')[t-1]['records']
    goals=['block_not_lifted','below_table','still_at_handover','can_not_lifted','can_away_from_basket','at_least_one_not_lifted','one_away','both_away','right_side_place_or_release','lift_alignment_or_contact','tea_not_raised','neither_raised','scanner_not_raised','both_raised_scan_alignment']
    todo=[r['seed']for r in data if r['outcome']in goals and r['seed']%n==k]
    while todo:
        done=[]
        for i in todo:
            if not (A/'field'/f'{t}-{i}.json').exists():continue
            fix(t,i,arms,src);done.append(i)
        if done:todo=[i for i in todo if i not in done]
        elif not any(str(A/'recovery182.py').encode()in p.read_bytes() for j in (0,1)for p in [Path('/proc')/(A/f'fix{t}-{j}.pid').read_text()/'cmdline']if p.exists()):break
        else:time.sleep(12)
    print('remaining',todo,flush=True)
if __name__=='__main__':
    try:main();os._exit(0)
    except Exception:traceback.print_exc();os._exit(1)
