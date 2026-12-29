"""Change ONLY the last target of the two full X label tests after confirming prefix identity."""
import os,sys,traceback,contextlib,subprocess,fcntl
from pathlib import Path
import numpy as np
from recoverwide import H,D,pack,read,save,digest,load
from recoverwide_action import aligned

def one(r,arms,fk,encode):
    from xpolicy import decode
    import arm183
    t,s,cut,n,k=r['t'],r['seed'],r['cut'],r['n'],r['key']
    src=D/'candidate'/(k+'.npz');paths=D/'candidate'/(k+'-plans.npz')
    if not src.exists():src=D/'frames'/k/'execution.npz';paths=src.parent/'plans.npz'
    buf=load(src);ee=buf['ee'];plans=load(paths)if len(ee)else {}
    act=buf['act'];q=buf['q'];before=act[len(ee):cut]
    row=pack.sim.bank(t)['by_seed'][str(s)]
    assert digest(act)==r['control']and digest(act[cut:])==r['suffix']
    assert row['text']==r['text']and row['episode_info']==r['params']
    registered=read(D/'diagnosis'/(k+'.json'))
    evidence=dict(t=t,seed=s,key=k,n=n,cut=cut,control=r['control'],source=r['prefix_type'])
    memo={registered['binary']['control']:registered['binary']}
    receipt=D/'issued'/(k+'.json')
    issued=read(receipt)if receipt.exists()else None
    if issued is not None:memo[issued['binary']['control']]=issued['binary']
    def simulate(z):
        sha=digest(z)
        if sha in memo:return memo[sha]
        traj,rec=pack.replay(t,s,row,ee,np.vstack([before,z]),plans,strict=False)
        assert rec['n']>cut
        err=max(float(np.max(abs(traj[name][:cut+1]-buf[name][:cut+1])))for name in ('q','robot','w'))
        assert err<1e-5
        rec.update(prefix_error=err,control=sha)
        memo[sha]=rec
        return rec
    visit=[aligned(r,buf,fk,encode,side)[1] for side in ('registered','issued')]
    def decode_all(v):
        return arm183.project(arms,q[cut].astype(float),decode(v).reshape(-1,2,8),pad=0.)[0]
    for i,label in enumerate(('registered','issued')):
        main=visit[i]
        original=decode_all(main)
        sha=digest(original)
        if i==0:assert sha==registered['binary']['control']
        elif issued is not None:assert sha==issued['binary']['control']
        mixed=main.copy();mixed[-1]=visit[1-i][-1]
        cmd=decode_all(mixed)
        assert np.array_equal(cmd[:-1],original[:-1])
        evidence[label]=dict(original=sha,shared=digest(cmd[:-1]),last_delta=float(abs(cmd[-1]-original[-1]).max()),
                             mixed=simulate(cmd))
    save(D/'terminal'/(k+'.json'),evidence)
def worker(rank,n,selection=None):
    import arm183,xdata
    from recoverwide_check import encoder
    os.nice(17);pack.init()
    arms=arm183.load(xdata.KIN);fk=xdata.FK();encode=encoder()
    for r in read(D/'frozen.json')['items'][rank::n]:
        if (D/'terminal.stop').exists():return
        k=r['key']
        if selection is not None and k not in selection:continue
        if (D/'terminal'/(k+'.json')).exists():continue
        try:
            with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):one(r,arms,fk,encode)
            print('terminal',k,flush=True)
        except Exception:
            print('error',k,flush=True);traceback.print_exc()
def main(n=6):
    from cpu import AP,B,cfg
    assert cfg['CUDA_VISIBLE_DEVICES']==''and cfg['VK_DRIVER_FILES']=='/dev/null'
    with (D/'terminal.lock').open('a+')as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (D/'terminal').mkdir(exist_ok=True)
        ps=[]
        for i in range(n):
            with (D/f'terminal-{i}.log').open('ab')as stream:
                ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),str(i),str(n)],cwd=B/'rpent',
                    env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
        print('workers',[p.pid for p in ps],flush=True)
        print('exit',[p.wait()for p in ps],flush=True)
        out=[read(D/'terminal'/(r['key']+'.json'))for r in read(D/'frozen.json')['items']]
        assert len(out)==124
        save(D/'terminal.json',dict(items=out))
def retry_failed():
    from cpu import AP,B,cfg
    assert cfg['CUDA_VISIBLE_DEVICES']==''and cfg['VK_DRIVER_FILES']=='/dev/null'
    keys={line.split()[1]for log in D.glob('terminal-*.log')for line in log.read_text().splitlines()
          if line.startswith('error xrecover186-')}
    todo=[k for k in sorted(keys)if not (D/'terminal'/(k+'.json')).is_file()]
    print('retry',todo,flush=True)
    if todo:
        subprocess.run([AP,'-Bu',Path(__file__).resolve(),'redo',*todo],cwd=B/'rpent',
            env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
            stdin=subprocess.DEVNULL,check=True)
    assert all((D/'terminal'/(k+'.json')).is_file()for k in todo)
if __name__=='__main__':
    if sys.argv[1:]==['retry']:
        retry_failed();sys.exit(0)
    if len(sys.argv)>1:
        try:
            if sys.argv[1]=='redo':worker(0,1,set(sys.argv[2:]))
            else:worker(*map(int,sys.argv[1:]))
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
