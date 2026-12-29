"""Cross-check scan correction on both X numerical replay and pi-GAR's joint replay."""
from recoverwide_axis import AxisCheck
from recoverwide import D,H,pack,read,save,digest
from semantic186 import panel
import numpy as np
from pathlib import Path
import sys,os,contextlib,subprocess,traceback
def one(s,source,arms):
    import arm183
    sim=pack.sim;t=4;os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    b=sim.bank(t);row=b['by_seed'][str(s)]
    if source=='x':
        path=H/'native186/scores/4/5'/str(s)
        with np.load(path/'tape.npz')as z:raw,w,st=(z[k]for k in ('commands','world','states'))
        a,_=arm183.project(arms,st[0,:14],raw.reshape(-1,2,8),pad=0.)
        ref=np.concatenate([w,st[:,None,26:29],st[:,None,33:36]],axis=1)
    else:
        path=sim.folder(t,s)
        a,_,ref=sim.tape(t,s)
    meta=read(path/'result.json')
    assert meta['seed']==s and meta['scenes']==b['sha256']and meta['text']==row['text']
    base,x,rays=sim.replay(t,s,row,a,0,ref,True)
    if source=='x':
        old=read(D/'axis'/f'{s}.json')
        assert digest(a)==old['commands'] and base==old['base']
    else:
        assert base['ok']==meta['success']and base['n']==meta['steps']
        assert np.max(np.abs(x['w']-ref))<1e-5
    ep=sim.make(t,s,row['episode_info'])
    try:
        links=[sim.Arm(ep.task.robot,v)for v in ('left','right')]
        limit=ep.task.step_lim
    finally:sim.close(ep)
    memo={};record=dict(seed=s,source=source,commands=digest(a),base=base)
    for wait,near,field in [(8,160,'near'),(160,0,'wait160')]:
        if source=='x'and field=='wait160':
            record[field]=old[field];continue
        rule=AxisCheck(x['w'][0],links,wait,near)
        record[field]=dict(edit=False,**base)
        for j,ray in enumerate(rays):
            branch=rule.step(j,x['q'][j],x['w'][j],ray)
            if branch is None:continue
            suffix,tag=branch
            if len(suffix)+j>limit:break
            trial=np.vstack([a[:j],suffix]);h=digest(trial)
            if h not in memo:
                m,y,_=sim.replay(t,s,row,trial,j,x['w'],True)
                assert m['error']==0 and np.array_equal(y['q'][:j+1],x['q'][:j+1])
                if m['ok']and m['stable']:
                    check,z,_=sim.replay(t,s,row,trial,j,x['w'],True)
                    assert m==check and all(np.array_equal(y[k],z[k])for k in y)
                    np.savez_compressed(D/'near'/(source+'-'+str(s)+'-'+str(j)+'.npz'),**z)
                memo[h]=m
            record[field]=dict(edit=True,**tag,**memo[h],control=h);break
    return record
def worker(rank,n):
    import arm183
    os.nice(17);pack.init();arms=arm183.load(H/'x185/kinematics.npz')
    for s,*_ in panel()[4]['cases'][rank::n]:
        for mode in ('x','pi'):
            if (D/'near.stop').exists():return
            f=D/'near'/(mode+'-'+str(s)+'.json')
            if f.exists():continue
            try:
                with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):r=one(s,mode,arms)
                save(f,r)
                print('near',mode,s,r['base']['ok'],r['near']['ok'],r['wait160']['ok'],flush=True)
            except Exception:
                print('error',mode,s,flush=True);traceback.print_exc()
def main(n=5):
    from cpu import AP,B,cfg
    assert not cfg['CUDA_VISIBLE_DEVICES']and cfg['VK_DRIVER_FILES']=='/dev/null'
    (D/'near').mkdir(exist_ok=True)
    ps=[]
    for i in range(n):
        with (D/f'near-{i}.log').open('ab')as stream:
            ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),str(i),str(n)],cwd=B/'rpent',
                env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
    print('workers',[p.pid for p in ps],flush=True)
    print('exit',[p.wait()for p in ps],flush=True)
    rows=[read(D/'near'/(mode+'-'+str(s)+'.json'))for s,*_ in panel()[4]['cases']for mode in ('x','pi')]
    assert len(rows)==96
    save(D/'near.json',dict(items=rows))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
