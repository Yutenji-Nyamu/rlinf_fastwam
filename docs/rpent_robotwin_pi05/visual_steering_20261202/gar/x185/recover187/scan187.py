"""A separate fixed online correction for scan_object. No scene-dependent choice.
Use only measurements at a 160-command boundary, preserve native training trajectories.
"""
from cohort187 import *
import contextlib,traceback,subprocess,time
OUT=D/'scan'
def step(arms,state,world,first,scanner):
    from scipy.spatial.transform import Rotation
    from recovery182 import lift,bridge
    import numpy as np
    axis=Rotation.from_quat(np.roll(scanner[3:],-1)).apply([0.,0.,-1.])
    tgt=scanner[:3]-.040*axis
    error=tgt-world[1]
    gap=float(np.linalg.norm(error))
    if gap>.21 or not (state[[6,13]]<.2).all() or not ((world[:2,2]-first[:2,2])>.03).all():return None
    object_hand=int(first[0,0]<0)
    end=state.copy()
    for k in range(2):
        sl=slice(k*7,k*7+6)
        try:end[sl]=lift(arms[k],state[sl],error*(.55 if k==object_hand else -.45))
        except ValueError:return None
    n=max(12,int(np.ceil(np.max(abs(state-end))/.032)))
    end[[6,13]]=0
    return np.vstack([bridge(state,end,n),np.tile(end,(8,1))]),gap
def evaluate(r):
    import numpy as np
    from xremedy186_pack import sim
    t=4;s=r['seed'];fp=OUT/f'{s}.json'
    if fp.exists():return
    row=sim.bank(t)['by_seed'][str(s)]
    os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    with np.load(path(t,s)/'tape.npz')as z:a=z['states'][1:,:14].astype(float)
    def run(use):
        ep=sim.make(t,s,row['episode_info'])
        try:
            task=ep.task
            assert task.get_info()==row['episode_info']
            ep.env.set_task_language(row['text'])
            arms=[sim.Arm(task.robot,k) for k in ('left','right')]
            _,first=sim.measure(ep);actions=[]
            for i,cmd in enumerate(a):
                if task.eval_success or task.take_action_cnt>=task.step_lim:break
                if use and i>0 and i%160==0:
                    q,w=sim.measure(ep)
                    edit=step(arms,q,w,first,task.scanner.get_functional_point(0))
                    if edit is not None:
                        change,gap=edit
                        actions.append([i,float(gap),len(change)])
                        for x in change:
                            if task.eval_success or task.take_action_cnt>=task.step_lim:break
                            task.take_action(np.array(x,float),action_type='qpos')
                        if task.eval_success or task.take_action_cnt>=task.step_lim:break
                task.take_action(cmd.copy(),action_type='qpos')
            passed=bool(task.eval_success)
            for _ in range(200):task.scene.step()
            return dict(passed=passed,stable=passed and bool(task.check_success()),n=int(task.take_action_cnt),events=actions)
        finally:sim.close(ep)
    base=run(False);edit=run(True)
    save(fp,dict(seed=s,reference=r['reactive'],base=base,edit=edit))
def worker(i,n):
    import xremedy186_pack as pack
    os.nice(15);pack.init()
    for r in [q for q in read(D/'cohort.json')['rows']if q['t']==4][i::n]:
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
        with (D/f'checkscan{i}.log').open('ab')as out:
            ps.append(subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i),str(n)],
                        env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',
                        stdout=out,stderr=out,stdin=subprocess.DEVNULL))
    print('return',[v.wait()for v in ps])
