"""Seal the four data pools. Use only the idle GPU interval inside the CPU verification."""
from pathlib import Path
import json,os,sys,subprocess,time
A=Path(__file__).resolve().parent
G=A.parents[1]
B=G.parents[2]
H=G/'handoff182'
V=H/'vision90'
def command(name,script,args,worker):
    with (A/(name+'.log')).open('ab')as log:
        p=subprocess.Popen([sys.executable,'-Bu',A/script,*args],env=worker,cwd=A,
                           stdout=log,stderr=log,stdin=subprocess.DEVNULL)
    (A/(name+'.pid')).write_text(str(p.pid))
    return p
def settings():
    path=[G/'train174-32-12',G/'apply141',G/'eval174ext',G/'native141',
          B/'ops',B/'inference',B/'training',B/'rlinf',B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar']
    return dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,path)),HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1',USE_TF='0',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
def verify():
    from eval182 import idle,save,read,D
    assert (D/'pause').exists()and read(D/'current.json')['phase']=='paused'
    begin=time.time()
    validator=command('assets','assets182.py',[],dict(settings(),CUDA_VISIBLE_DEVICES=''))
    # The research-only model has no route to the foreground evaluator or its results.
    diag=None
    try:
        # Input-matched optimizer check during the first GPU handoff after photography.
        if (H/'guarded182.json').is_file() and not (H/'controlled-guarded182.json').exists() and not read(H/'cache-choice.json')['forward']:
            idle()
            if not (A/'hold.frames').exists():
                test=command('cold-proof','train182.py',['cache-proof'],dict(os.environ,CUDA_VISIBLE_DEVICES='5,6'))
                code=test.wait()
                print('paired verify',code,flush=True)
        if not (V/'paired.json').exists() and (V/'checks.json').exists()and len(read(V/'checks.json'))==45:
            idle()
            if not(A/'hold.frames').exists():
                diag=command('testvision-gpu','rgbtest182.py',['run'],dict(settings(),CUDA_VISIBLE_DEVICES='5,6'))
        cpu=validator.wait()
        cpu_sec=time.time()-begin
        assert cpu==0,('data audit',cpu)
        info=read(A/'assets182.json')
        assert info['goal']==info['episodes']==1909 and info['views']==443582*3
    finally:
        if validator.poll()is None:validator.wait()
        if diag is not None:diag.wait()
    record=dict(cpu_seconds=round(cpu_sec,1),total_s=round(time.time()-begin,1),episodes=info['episodes'],
                controls=info['controls'],starts=info['starts'],views=info['views'],gib=info['gib'],
                diagnostic=diag.returncode if diag is not None else None,paired=(V/'paired.json').exists())
    save(A/'sealed.json',record)
    print('complete',record,flush=True)
if __name__=='__main__':verify()
