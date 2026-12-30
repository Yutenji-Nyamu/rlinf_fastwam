"""Offline privileged sensitivity check. Reuse the earliest accepted command only.
Simulate whether hitting that actual target with a smooth displacement helps or hurts.
The intervention is defined once for every task. It is not an online score or admission test.
"""
from cohort187 import *
import contextlib,traceback,subprocess,time
OUT=D/'force'
def recenter(a,c,scale):
    import numpy as np
    from recovery182 import ramp
    y=a.copy();start=c['start'];end=c['end']
    data={};pivots=[]
    for goal in c['decision']['gar']['goals']:
        k=start+goal['slot']-1;off=goal['offset']
        assert start<=k<end and end<=len(a)and off in [0,6,7,13]
        width=len(goal['values'])
        key=(off,width)
        sl=slice(off,off+width)
        delta=np.asarray(goal['values'])-a[k,sl]
        data.setdefault(key,{})[k]=delta
        pivots.append((k,sl,np.array(goal['values'])))
    for (off,width),times in data.items():
        radius=28 if width==6 else 12
        pts={**times}
        for k in times:
            for u in [max(start-1,k-radius),min(end,k+radius)]:
                if all(abs(u-i)>=radius or u in (start-1,end) for i in times):
                    pts.setdefault(u,np.zeros(width))
        knots=sorted(pts)
        for i,j in zip(knots,knots[1:]):
            ids=np.arange(i+1,j+1); ids=ids[(ids>=start)&(ids<end)]
            w=ramp((ids-i)/(j-i))[:,None]
            sl=slice(off,off+width)
            y[ids,sl]+=scale*((1-w)*pts[i]+w*pts[j])
    y[start:end,[6,13]]=y[start:end,[6,13]].clip(0,1)
    if scale==1:
        for k,sl,value in pivots:assert np.allclose(y[k,sl],value,atol=1e-6)
    assert np.array_equal(a[:start],y[:start]) and np.array_equal(a[end:],y[end:])
    return y

def evaluate(r):
    import numpy as np
    from xremedy186_pack import sim
    t=r['t'];s=r['seed'];fp=OUT/f'{t}-{s}.json'
    if fp.exists():return
    row=sim.bank(t)['by_seed'][str(s)]
    os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    scene=path(t,s)
    c=next(c for c in read(scene/'result.json')['calls']if c['decision']['gar']['goals'])
    with np.load(scene/'tape.npz')as z:
        a=z['states'][1:,:14].astype(float)
        w=np.concatenate([z['world'],z['states'][:,None,26:29],z['states'][:,None,33:36]],axis=1)
    base,b,_=sim.replay(t,s,row,a,0,w)
    cut=c['start']
    tests=[]
    for scale in [0.5,1.]:
        cmd=recenter(a,c,scale)
        if base['n']<=cut:
            tests.append(dict(scale=scale,active=False,**base));continue
        trial,x,_=sim.replay(t,s,row,cmd,cut,b['w'])
        assert trial['error']<1e-5
        choices=[k for k in range(14)if k not in (6,13)]
        peak=float(np.max(np.abs(np.diff(cmd[cut:c['end'],choices],axis=0))))
        tests.append(dict(scale=scale,active=True,peak=peak,**trial))
    save(fp,dict(seed=s,task=t,reference=r['reactive'],base=base,edits=tests,
            start=cut,roles=[x['role']for x in c['decision']['gar']['goals']]))
def worker(i,n):
    import xremedy186_pack as pack
    os.nice(15);pack.init()
    for r in [q for q in read(D/'commands187.json')if q['goals']][i::n]:
        print('check',r['seed'],flush=True)
        with open(os.devnull,'w')as y,contextlib.redirect_stdout(y):evaluate(r)
if __name__=='__main__':
    if len(sys.argv)>2:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    from cpu import AP,cfg
    n=int(sys.argv[1])
    OUT.mkdir(exist_ok=True)
    ps=[]
    for i in range(n):
        with (D/f'checkforce{i}.log').open('ab')as out:
            ps.append(subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i),str(n)],
                        env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',
                        stdout=out,stderr=out,stdin=subprocess.DEVNULL))
    print('return',[v.wait()for v in ps])
