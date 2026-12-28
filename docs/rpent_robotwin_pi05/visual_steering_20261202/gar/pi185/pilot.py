"""Isolated distributed update pilot on the verified five-task smoke bank."""
from pathlib import Path
import sys,time,os,json,shutil,statistics,subprocess
P=Path(__file__).resolve().parent
M=P.parent
G=M.parent
sys.path[:0]=[str(P),str(M/'five182'),str(M)]
from build182 import env,B,PY,read,write
from accum import patch
import maps174
W=G/'handoff182'
T=G/'train182-joint-32-12'
D=G/'pilot185-64-12'
def prepare():
    D.mkdir(exist_ok=True)
    assert D.resolve()==D and not (D/'passed143.json').exists()
    for f in list(T.glob('*.py'))+[T/k for k in ('label114.json','mix143.json','pool140d_labels.json')]:
        shutil.copyfile(f,D/f.name)
    patch(D)
    write(D/'active159.json',dict(part=0,map=str(W/'smoke/active/64-0/slots.npy')))
    return D

if __name__=='__main__':
    if 'stage' in sys.argv:
        prepare()
        subprocess.run([PY,'-Bu',D/'train142.py','check'],env=dict(env(D),CUDA_VISIBLE_DEVICES=''),cwd=B,check=True)
        print('Staged B64 check passed',flush=True)
    else:
        assert read(M/'five182/foreground.json')['name']=='pi185_probe'
        assert os.environ['CUDA_VISIBLE_DEVICES']=='5,6'
        if not (D/'passed143.json').exists():
            with maps174.lease(W/'smoke/active/64-0',True):
                subprocess.run([PY,'-Bu',D/'train142.py','probe'],env=dict(env(D),CUDA_VISIBLE_DEVICES='5,6'),cwd=B,check=True)
        r=read(D/'passed143.json')
        a,b=r['rows']
        sec=statistics.median(max(x,y) for x,y in zip(a['step_seconds'][5:11],b['step_seconds'][5:11]))
        assert all(x['step']==12 and sum(x['hist'])==384 and x['cache']['batches']==24 for x in (a,b))
        result=dict(batch=64,seconds=sec,windows_sec=64/sec,peak=[x['allocated'] for x in (a,b)],updates=r['updates'])
        write(W/'pi185/probe.json',result);print(result,flush=True)
