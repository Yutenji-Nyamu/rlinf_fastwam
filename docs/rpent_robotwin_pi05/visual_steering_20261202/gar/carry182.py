"""A paired test of shifting the lift towards each shoulder and of retiming the second carry."""
from variant182 import *
from sim_cpu79 import prepare_physics
from select182 import trajectory
L=A/'carry182'
def build(arms,m,kind,side):
    d=root(3,m['episode'])
    raw=np.load(d/'q.npy').astype(float)
    a,c,b,_=transfer(m)
    if side and 'late' in kind:
        # Left release first. Begin the second arc from the waiting pose.
        a=m['runs'][0][-1][1]+3;b=m['runs'][1][-1][0]-5;c=round(a+.5*(b-a))
    arm=arms[side]
    x=raw[:,7*side:7*side+6]
    def point(k):
        if k in (a,b):return np.zeros(6)
        xyz=arm.fk(x[k])[:3]
        toward=arm.anchors[1]-xyz;toward[2]=0;toward/=np.linalg.norm(toward)
        ratio=float(kind.split('_')[0][1:])/100. if kind.startswith('r') else (1.0 if 'inward' in kind else 0.)
        delta=(np.array([0,0,1.0])+toward*ratio)*.047*pulse(k,a,c,b)
        return lift(arm,x[k],delta)-x[k]
    ids=sorted(set([*range(a,b,3),c,b]))
    dx=np.stack([point(k)for k in ids])
    out=x+np.stack([np.interp(np.arange(len(x)),ids,d)for d in dx.T],1)
    return out[1:],(a,c,b)
def test(r,arms,kind):
    i=r['i'];folder=root(3,i);out=L/kind
    name=r['key']
    receipt=out/(name+'.json')
    if receipt.is_file():return
    m=read(folder/'meta.json')
    raw=np.load(folder/'q.npy').astype(float)
    base=np.load(folder/'base.npz')['w']
    cmd=raw[1:].copy();spans=[]
    try:
        for j in range(2):
            cmd[:,j*7:j*7+6],span=build(arms,m,kind,j);spans.append(span)
        joint_peak=float(np.abs(np.diff(cmd[:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)).max())
        if joint_peak>max(.245,np.abs(np.diff(raw,axis=0)).max()+.065):raise ValueError('jump')
    except ValueError as er:
        write(receipt,dict(k=name,seed=r['seed'],ok=False,why=str(er)))
        return
    # Keep the unchanged endpoint as well as the post-release trajectory.
    with open(os.devnull,'w')as sink,contextlib.redirect_stdout(sink):info,y=play(3,i,cmd)
    n=info['n']
    own=[]
    for j,(a,c,b)in enumerate(spans):
        cmdz=arms[j].fk(cmd[c-1,7*j:7*j+6])[2]
        rawz=arms[j].fk(raw[c,7*j:7*j+6])[2]
        obj=(y['w'][:min(n+1,len(base)),j]-base[:min(n+1,len(base)),j])*1000
        ee=(y['w'][:min(n+1,len(base)),j-2]-base[:min(n+1,len(base)),j-2])*1000
        med=float(np.median(obj[c-5:c+6,2]))
        own.append(dict(side=j,start=a,center=c,end=b,mid=round(med,2),
            distance=round(float(np.linalg.norm(ee[b])),2),
            dz=round(float(obj[c,2]),2),ee=round(float(ee[c,2]),2),
            err=round(float(abs((cmdz-rawz)*1000-ee[c,2])),2),
            side_mm=round(float(np.linalg.norm(ee[c,:2])),2)))
    info.update(k=name,seed=r['seed'],spans=own,peak=round(joint_peak,5))
    info['ok']=bool(info['success']and info['stable']and info['info_ok']and n==r['n']
                    and all(20<=v['mid']<=75 and v['distance']<=8 for v in own))
    out.mkdir(exist_ok=True,parents=True)
    if info['ok']:np.savez_compressed(out/(name+'.npz'),**y)
    write(receipt,info)
def main():
    prepare_physics();init()
    rows=sorted((x for x in read(A/'study.json')['items']if x['t']==3 and x['style']=='lift_high'),key=lambda r:r['i'])
    m=read(root(3,0)/'meta.json');e=make(3,m['seed'],m['params'])
    arms=[Arm(e.task.robot,s)for s in ('left','right')];close(e)
    for k in sys.argv[2:]:
        for mode in sys.argv[1].split(','):
            test(rows[int(k)],arms,mode);print(mode,k,flush=True)
if __name__=='__main__':
    try:main();sys.stdout.flush();os._exit(0)
    except BaseException:traceback.print_exc();os._exit(1)
