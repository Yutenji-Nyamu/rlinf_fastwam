"""Follow the reserved two-card simulation comparison once. Never enters the scored renderer."""
from concurrent.futures import ThreadPoolExecutor
import sys, os, traceback
from pathlib import Path
sys.path.append(str(Path.home()/'deployment-20261130/dojo-kit-reuse56'))
import sim_trial_queue as s
from size_runtime import EVALUATION

ROOT=s.TRIAL/'accel75'
HERE=Path(__file__).resolve().parent

def stage(card,check):
    log=ROOT/f'gpu-{card}.log'
    if card==5:
        env=s.environment(5)
        env.update(SIM_TWIN_TASK='put_object_cabinet',RT_STATIC75='1')
        env['PYTHONPATH']+=os.pathsep+str(HERE)
        dst=ROOT/'detached'
        output=dst/'plate75.json'
        assert s.read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==5
        assert int(env['CUDA_VISIBLE_DEVICES'])==5
        call=[s.AP,'-Bu',HERE/'sim_twin_rt.py','capture',dst]
        work=s.B/'rpent'
        assert (EVALUATION/'cabinet-base-cabinet-train-origin192-v1/formal/A/seed-53/input-0250.npz').is_file()
        if not check:dst.mkdir()
    else:
        plan=s.read(s.FORMAL/'plan.json')
        work=Path(plan['training_source'])
        env={**os.environ,**s.read(s.FORMAL/'training-environment.json')}
        cfg=s.read(s.FORMAL/'native-g6.json')
        assert cfg['gpu']==6 and cfg['device_view']['uuid'].startswith('GPU-')
        env.update(CUDA_VISIBLE_DEVICES=cfg['device_view']['uuid'],OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
                   PYTHONPATH=os.pathsep.join([str(work),env.get('PYTHONPATH','')]))
        for t in (550,600):assert (ROOT/f'plate-{t}.npy').is_file()
        call=[plan['python'],'-Bu',HERE/'sim_cross75.py',s.FORMAL,ROOT]
        output=ROOT/'cross.json'
    assert Path(call[2]).is_file() and Path(call[0]).is_file()
    if check:return
    seconds=s.bound(call,env,work,log,360,card)
    assert len(s.read(output))==(6 if card==5 else 8)
    return dict(seconds=seconds,output=output.name)

def launch(card):
    try:return stage(card,False)
    except Exception:return dict(error=traceback.format_exc())

if __name__=='__main__':
    for i in [5,6]:stage(i,True)
    print('preflight OK',flush=True)
    if sys.argv[1:]==['run']:
        assert len(s.read(ROOT.parents[1]/'cabinet-priority/controlled-73/complete.json'))==15
        (ROOT/'once.json').rename(ROOT/'started.json')
        with ThreadPoolExecutor(2)as pool:
            result=list(pool.map(launch,(5,6)))
        s.save(ROOT/'returned.json',result)
