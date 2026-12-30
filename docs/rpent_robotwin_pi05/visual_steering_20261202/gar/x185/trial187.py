import os,sys,json,time,subprocess
from pathlib import Path
bench=Path(__file__).resolve().parent
M=bench.parents[1]
B=M.parent.parents[2]
sys.path.insert(0,str(B/'ops'))
from size_runtime import AP,environment
def run(card,label,n=235,seed=816,t=0):
    env=environment(card)
    env.update(PYTHONPATH=env['PYTHONPATH']+':'+str(B/'ops')+':'+str(M/'multi181'),SIM_TWIN_TASK=json.loads((M/'multi181/order.json').read_text())[t],HF_HUB_OFFLINE='1')
    assert str(card)==env['CUDA_VISIBLE_DEVICES'] and json.loads(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']).read_text())['physical_gpu']==card
    exe=[str(AP),'-Bu',str(bench/'eecheck187.py'),str(t),str(seed),str(n),str(card),str(bench),label]
    print('start',time.time(),card,label,flush=True)
    with (bench/(label+'.log')).open('wb')as stream:
        rc=subprocess.run(exe,cwd=B/'rpent',env=env,stdout=stream,stderr=stream,stdin=subprocess.DEVNULL,timeout=540).returncode
    print('exit',rc,time.time(),flush=True)
    if rc:raise RuntimeError(label)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        card,k,n=arg.split(',')
        run(int(card),k,int(n))
