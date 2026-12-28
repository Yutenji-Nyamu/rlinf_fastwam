"""Prepare the independent five-task joint deck. Do not change the running baseline."""
from pathlib import Path
import sys,os,shutil,subprocess,hashlib,json
from pilot import G,W,T,M,write,read,PY,B,env
import accum,joint_worker185

D=G/'train185-joint-64-12'
J=W/'joint185'
LABELS=Path('/data2')/Path.home().name/'gar183/omni185-fp16'

def prepare():
    assert read(J/'audit185.json')['physical_starts']==617684
    assert read(J/'draws64.json')['steps']==125000
    D.mkdir(exist_ok=False)
    for f in list(T.glob('*.py'))+[T/k for k in ('label114.json','mix143.json','pool140d_labels.json')]:
        shutil.copyfile(f,D/f.name)
    accum.patch(D)
    joint_worker185.patch(D)
    write(D/'active159.json',dict(part=0,map=str(J/'active/64-0/slots.npy')))
    write(D/'joint185-code.json',{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in D.glob('*.py')})
    return D

def environment():
    return dict(env(D),GAR185_LABELS=str(LABELS),GAR185_HOME=str(W))

if __name__=='__main__':
    if sys.argv[1:] == ['stage']:prepare()
    assert read(D/'active159.json')['map']==str(J/'active/64-0/slots.npy')
    subprocess.run([PY,'-Bu',D/'train142.py','check'],env=dict(environment(),CUDA_VISIBLE_DEVICES=''),cwd=B,check=True)
    print('verified joint CPU config',flush=True)
