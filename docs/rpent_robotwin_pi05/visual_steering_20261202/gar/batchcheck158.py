from probe158 import *
from run152 import PY,env
def run():
    rows=[]
    for w in [32,64]:
        p=directory(w,12)
        subprocess.run([PY,'-Bu',M/'probe158.py','sparse',str(w),'12'],cwd=B,env=dict(env(p),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True)
        rows.append(read(p/'sparse.json'))
    assert len({r['inputs'] for r in rows})==1
    write(M/'batchcheck158.json',rows)
if __name__=='__main__':run()
