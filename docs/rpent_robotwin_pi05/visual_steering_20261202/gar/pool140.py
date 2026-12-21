"""CPU-only physics comparisons (requires RoboTwin environment and original evaluation data).
Pipe JSONL from pool140_extract.py into: python pool140.py MODE [shard n]
CUDA and Vulkan must be disabled externally, as in cabinet_cpu_replay.py.
"""
import sys
import json, numpy as np, os, gc, io, contextlib
from scipy.interpolate import PchipInterpolator
from cabinet_preview75 import api

def spans(k,m,a,b,c,q,anchor=False):
    """Return semantic groups of issued targets. b is the last supervised step."""
    x=np.vstack([q,c[a:b]])
    n=b-a
    parts=[]
    def add(start,end,col,kind):
        if 0<=start<end<=n:
            parts.append((int(start),int(end),col,kind))
    def grip(s,e,col,name):
        # Include reopening before a regrasp and the final close. Ignore tiny resting changes.
        h=x[s:e+1,col]
        motion=np.flatnonzero(abs(np.diff(h))>.001)
        if len(motion):add(s+motion[0],s+motion[-1]+1,col,name)
    def grab(s,e,col,what):
        close=int(np.flatnonzero(x[s:e+1,col+6] <.95)[0])+s-1
        # Split the approach from contact at the largest joint deviation.
        v=x[s:close+1,col:col+6]
        w=np.linspace(0.,1.,len(v))[:,None]
        y=v[0]+(v[-1]-v[0])*w*w*(3-2*w)
        turn=int(np.argmax(np.linalg.norm(v-y,axis=1)))+s
        if anchor and what=='handle':
            # Detect the pause before the short final approach to the handle.
            speed=np.linalg.norm(np.diff(v,axis=0),axis=1)
            p,r=round(.48*len(speed)),round(.88*len(speed))
            turn=s+p+int(np.argmin(speed[p:r]))
        add(s,turn,col,'approach_'+what)
        add(turn,close,col,what)
        grip(close,e,col+6,'close_'+what)
    if k=='placement75':
        trigger=m['trigger'][1]
        if trigger=='release':
            add(0,n,6,'release')
        else:
            s=int(np.flatnonzero(x[1:,6]>.05)[0])
            add(s,n,6,'release')
            if trigger=='align':
                add(0,12,0,'clear_edge')
                add(12,20,0,'across')
                add(20,32,0,'place')
            elif trigger=='carry':
                add(5,s,0,'place')
            else:
                for st in m['stages']:
                    if st['stage']!='release':
                        add(st['start']-a,st['stop']-a,0,st['stage'])
    elif 'spec' in m:
        if k=='reopen113':
            add(0,35,7,'return')
            grip(0,35,13,'right_open')
            off=35
        else:
            add(0,31,0,'approach_pick')
            add(31,49,0,'pick')
            add(49,64,6,'close_pick')
            add(203,n,0,'lift')
            off=64
        add(off,off+49,7,'approach_handle')
        add(off+49,off+67,7,'handle')
        grip(off+67,off+85,13,'close_handle')
        add(off+85,min(off+133,n),7,'pull')
    else:
        pulls=[]
        for stage in m['stages']:
            st=stage['stage']
            s=stage['start']-a
            e=min(n,stage['stop']-a)
            if s>=n:break
            if st=='pull':pulls.append((s,e))
            elif st=='release':grip(s,e,6,'left_open')
            elif st=='regrasp':grab(s,e,0,'pick')
            elif st=='handle':grab(s,e,7,'handle')
            else:add(s,e,0,st)
        if pulls:add(pulls[0][0],pulls[-1][1],7,'pull')
    return sorted(parts)

def simple(k,m,a,b,c,q,anchor=False):
    parts=spans(k,m,a,b,c,q,anchor)
    x=np.vstack([q,c[a:b]])
    y=np.tile(q,(b-a+1,1))
    for s,e,col,name in parts:
        sl=slice(col,col+(1 if col in (6,13) else 6))
        w=np.linspace(0.,1.,e-s+1)[:,None]
        if col in (0,7) and not (k=='placement75' and m['trigger'][1]=='align'):
            w=w*w*(3-2*w)
        y[s:e+1,sl]=y[s,sl]+w*(x[e,sl]-y[s,sl])
        y[e:,sl]=x[e,sl]
    d=c.copy()
    d[a:b]=y[1:]
    return d,[(role,a+s,a+e,col) for s,e,col,role in parts]

def simplify(k,m,a,b,c,q,limit):
    """Interpolate each arm and jaw independently. Knots are one-based issued action indices."""
    x=np.vstack([q,c[a:b]])
    n=b-a
    y=np.tile(q,(n+1,1))
    labels=[]
    for col,w in ((0,6),(6,1),(7,6),(13,1)):
        v=x[:,col:col+w]
        jaw=w==1
        knots={0:'current'}
        def mark(j,kind):
            if 0<j<=n:
                knots[j]=kind
        def region(j):
            for stage in m.get('stages',[]):
                if stage['start'] < j+a <= stage['stop']:return stage['stage']
            if k=='reopen113':
                return 'return' if j<=35 else ('handle' if j<=120 else 'pull')
            if k=='prevent113':
                return 'regrasp' if j<=64 else ('handle' if j<=149 else ('pull' if j<=203 else 'lift'))
            return m['trigger'][1]
        stop=.001 if jaw else .0003
        # Excursions begin after the last unchanged state and end at the last moving point.
        change=np.max(abs(np.diff(v,axis=0)),axis=1)>stop
        runs=np.flatnonzero(np.diff(np.r_[0,change,0])).reshape(-1,2)
        for l,r in runs:
            if np.max(np.ptp(v[l:r+1],axis=0)) < (.035 if jaw else .04):continue
            mark(l,region(l+1)+'_begin')
            mark(r,region(r)+'_end')
        if not jaw:
            for s in m.get('stages',[]):
                if s['arm']!=('left' if col==0 else 'right'):continue
                kind=s['stage']
                if kind in ['clear_bar','away','home','clear_edge','center','withdraw','lower']:
                    mark(s['stop']-a,kind)
            if k=='reopen113' and col==7:mark(35,'return')
            if k=='placement75' and col==0 and m['trigger'][1]=='align':
                mark(12,'clear_edge')
                mark(20,'across')
                mark(32,'place')
        bound=.025 if jaw else np.deg2rad(limit)
        while True:
            order=sorted(knots)
            if len(order)==1:
                pred=np.tile(v[0],(n+1,1))
            elif jaw:
                pred=np.interp(np.arange(n+1),order,v[order,0])[:,None]
            else:
                pred=PchipInterpolator(order,v[order])(np.minimum(order[-1],np.arange(n+1)))
            err=np.max(abs(pred-v),axis=1)
            j=int(np.argmax(err))
            if err[j]<=bound:break
            mark(j,region(j)+'_turn')
        y[:,col:col+w]=pred
        labels.extend((kind,int(j+a),col) for j,kind in knots.items() if j)
    out=c.copy()
    out[a:b]=y[1:]
    return out,sorted(labels,key=lambda row:(row[1],row[2]))

from size_runtime import B,EVALUATION
def tape(k,m,a,b,c):
    f=B/'size-ranking-1207'/'cabinet-priority'
    opts=m.get('options',{})
    seed=m['seed']
    if 'spec'in m:
        tape=f/'iteration113'/k/f'seed-{seed}'/'tape.npz'
        return np.load(tape)['commands'].astype(float)
    arm=opts.get('arm','regrasp50k-best' if k=='placement75'else 'slot1-final')
    folder=EVALUATION/f'cabinet-{arm}-cabinet-train-origin192-v1/formal/A/seed-{seed}'
    x=c.copy()
    for line in (folder/'chunks.jsonl').read_text().splitlines():
        entry=json.loads(line)
        s=entry['start'];e=min(a,entry['end'])
        if s>=a:break
        with np.load(folder/f'input-{s:04d}.npz') as img:x[s:e]=img['actions'][:e-s]
    if k=='placement75' and opts.get('iteration'):
        y=f/'iteration75'/k/f'seed-{seed}'/m['source']/'issued_teacher.npy'
        x[a:]=np.load(y)
    return x
def play(sim, seed, c, a, b, q):
    ep=sim['restore'](seed)
    t=ep.task
    probe=sim['touched'](t,[t.object,t.cabinet])
    initial=sim['points'](t).copy()
    error=0.;up=0.
    contacts=[]
    for j,u in enumerate(c,1):
        t.take_action(u.copy(),action_type='qpos')
        if j==a:
            error=float(np.max(abs(q-ep.env._robot_state(ep.sub)['qpos_target14'])))
        if j==b:
            xyz=sim['points'](t).copy()
            contacts=probe().tolist();up=round(1000*float(xyz[0,2]-initial[0,2]),2)
        if t.eval_success:break
    fin=sim['points'](t)
    return dict(up_mm=up,handoff_error=error,drawer_mm=round(1000*float(initial[1,1]-fin[1,1]),1),success=bool(t.eval_success),end=j,contacts=contacts,xy_mm=np.round(1000*(fin[0]-fin[1]),1).tolist())


def measure(sim, mode, k, i, m, a, b, c, q):
    c=np.asarray(c);q=np.asarray(q)
    extra={}
    if mode=='base':
        x=c
    elif mode=='dense':
        x,extra['labels']=simplify(k,m,a,b,c,q,2.)
    else:
        x=tape(k,m,a,b,c)
        if mode=='control':
            extra.update(prefix_gap=float(abs(x[:a]-c[:a]).max()),post_gap=float(abs(x[a:]-c[a:]).max()))
        elif mode in ('sparse','handle'):
            d,extra['parts']=simple(k,m,a,b,c,q,mode=='handle')
            x[a:b]=d[a:b]
        elif mode=='fine':
            d,extra['labels']=simplify(k,m,a,b,c,q,2.)
            x[a:b]=d[a:b]
        else:
            raise ValueError(mode)
    result=play(sim,m['seed'],x,a,b,q)
    if mode in ('base','dense'):
        result.pop('handoff_error')
        result.pop('up_mm')
    if mode=='base':
        result.pop('drawer_mm')
    return dict(k=k,i=i,seed=m['seed'],**result,**extra)


if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    mode=sys.argv[1]
    worker,n=(map(int,sys.argv[2:]) if len(sys.argv)>2 else (0,1))
    sim=api()
    for row in list(map(json.loads,sys.stdin))[worker::n]:
        with contextlib.redirect_stdout(io.StringIO()):
            result=measure(sim,mode,*row)
        print('P140 '+json.dumps(result),flush=True)
        gc.collect()
    os._exit(0)
