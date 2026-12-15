"""Run the paired, live head-camera probe after the concurrency benchmark."""
from sim_bench61 import s,sys,Path,time,shutil,traceback,ThreadPoolExecutor,os
from sim_spatial_run import UPSTREAM
def paired(root,tag):
    case=root/tag/'0/case'
    worker=case/'worker'
    worker.mkdir(parents=True)
    shutil.copyfile(root.parent/'accel59/width/DE/0/tape.npz',case.parent/'tape.npz')
    plan=s.read(s.FORMAL/'plan.json')
    src=Path(plan["training_source"])
    env={**os.environ,**s.read(s.FORMAL/'training-environment.json')}
    env.update(CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/'native-g6.json')["device_view"]["uuid"],
        OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",PYTHONPATH=os.pathsep.join([str(src),str(UPSTREAM),env.get("PYTHONPATH","")]))
    def policy():
        try:s.bound([plan["python"],"-uB",s.OPS/"sim_live61.py",s.FORMAL,root,worker],env,src,case/'policy.log',1650,6)
        except Exception:
            (worker/'failed').touch()
            raise
    with ThreadPoolExecutor(1) as pool:
        job=pool.submit(policy)
        try:s.dojo(case,'DE','head_pair',5,shard=0)
        except Exception:
            (worker/'failed').touch()
            raise
        finally:job.result()
    assert (worker/'done').is_file()
    print((worker/'completed-waves.jsonl').read_text()[-550:],flush=True)
if __name__=='__main__':
    root=Path(sys.argv[1])
    if len(sys.argv)==2:
        s.subprocess.run([sys.executable,"-Bu",root/'src/sim_detour61.py',root],cwd=s.B)
    try:paired(root,'policy' if len(sys.argv)<3 else sys.argv[2])
    except Exception:traceback.print_exc()
    if (root/'src/sim_extra61.py').exists():s.subprocess.run([sys.executable,'-Bu',root/'src/sim_extra61.py',root],check=True)
