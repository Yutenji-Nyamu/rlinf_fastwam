"""One isolated replacement after the collision audit. Use only during the approved card 5 camera run."""
from pathlib import Path
import sys,os,subprocess,fcntl,traceback,time
import recoverwide_gpu as cam
from recoverwide import H,D,X,M,B,read,save,load,digest
import numpy as np
F=D/'alternative'
K='xrecover186-0-53-smooth'
def prepare():
    import recoverwide_check as check
    from recoverwide_action import aligned
    r=read(F/'candidate'/(K+'.json'))
    assert (r['t'],r['seed'],r['n'],r['cut'])==(0,53,264,30)
    assert r['control']=='3d05f68a9ad16ceb3a28b64c13278e7e4e077d49492e1b58e12d6d00baa2049b'
    v=load(F/'candidate'/(K+'.npz'))
    assert digest(v['act'])==r['control']and not len(v['ee'])
    old=load(H/'native186/scores/0/5/53/tape.npz');ref=old['states'][:31]
    r['original_error']=max(float(abs(v['q'][:31]-ref[:,:14]).max()),float(abs(v['robot'][:31]-ref[:,14:]).max()),
                       float(abs(v['w'][:31,:-2]-old['world'][:31]).max()))
    r.update(prefix_type='alternate_ik',control_space='qpos',shortcut=False)
    assert r['native_sha']==digest(old['commands'])
    save(F/'frozen.json',dict(items=[r],episodes=1,starts=234,frames=264))
    encode=check.encoder();fk=check.xd.FK()
    state,act=aligned(r,v,fk,encode);_,nextq=aligned(r,v,fk,encode,'registered')
    save(F/'issued'/(K+'.json'),dict(key=K,control=r['control'],observed=digest(state),encoded=digest(act),plain=digest(nextq)))
    return r
def readback(r):
    import recoverwide_check as check
    check.D=F;check.JOBS=F/'checks_issued'
    item=check.one(r,check.encoder(),check.xd.FK())
    assert item['checked_windows']==item['checked_rgb']==234 and item['drift']==0
    check.final()
def main():
    from size_runtime import AP,environment
    with (F/'replace.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        row=prepare()
        cam.D=F
        if not cam.complete(row):
            assert not (D/'hold').exists() and not(F/'hold').exists()and not(D/'done.json').exists()
            u=cam.usage();print('begin',u,flush=True)
            assert u['gpu'][0][0]==5 and u['gpu'][0][1]<70500 and u['ram']>96 and u['data']>24
            current=read(D/'current.json')
            assert current['alive']>0 and time.time()-current['time']<45
            wave=F/('cameras-'+str(time.time_ns()));wave.mkdir()
            cfg=environment(5)
            cfg.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONFAULTHANDLER='1',
                       SOLVER_CACHE_VERIFIED=str(M.parents[2]/'solver-cache-verified.json'))
            cfg['PYTHONPATH']+=os.pathsep+str(B/'ops')
            with (wave/'0.log').open('ab')as stream:
                pr=subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),'worker',str(wave)],env=cfg,cwd=B/'rpent',
                         stdin=subprocess.DEVNULL,stdout=stream,stderr=stream)
                print('worker',wave.name,pr.pid,flush=True)
                (wave/'0.pid').write_text(str(pr.pid))
                while pr.poll()is None:
                    state=cam.usage()
                    save(F/'camera.json',dict(**state,pid=pr.pid))
                    if state['gpu'][0][1]>79500 or state['ram']<64 or state['data']<20 or time.time()-(wave/'0.log').stat().st_mtime>900:
                        pr.terminate();pr.wait(20);break
                    time.sleep(5)
                assert pr.wait()==0
        assert cam.check()['complete']
        print('end',cam.usage(),flush=True)
        readback(read(F/'frames'/K/'pass.json'))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:
            assert os.environ['CUDA_VISIBLE_DEVICES']=='5'
            cam.D=F;cam.worker(Path(sys.argv[2]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
