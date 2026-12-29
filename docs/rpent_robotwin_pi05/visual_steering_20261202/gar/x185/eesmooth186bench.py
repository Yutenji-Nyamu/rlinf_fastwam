"""Single-process CPU conversion on the first 160 commands of each native rollout."""
from eesmooth186 import H,read,save,panel,digest,convert,arm183,OUT,metrics,WINDOW
from time import perf_counter,process_time
from statistics import median
from itertools import permutations
import os,numpy as np

def run():
    os.nice(10)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    arms=arm183.load(H/'x185/kinematics.npz')
    modes=('dense','pchip','batch')
    order=list(permutations(modes))
    rows=[]
    for t,task in enumerate(panel()):
        for i,case in enumerate(task['cases']):
            s=case[0]
            src=H/'native186/scores'/str(t)/'5'/str(s)
            data=read(src/'result.json')
            with np.load(src/'tape.npz') as z:
                a,state=z['commands'],z['states']
            assert digest(a)==data['hashes']['commands']
            if len(a)<WINDOW:continue
            a=a[:WINDOW].reshape(-1,2,8)
            init=state[0,:14]
            out=dict(t=t,seed=s)
            for mode in order[i%6]:
                wall=perf_counter()
                tic=process_time()
                if mode=='dense':
                    q=arm183.project(arms,init,a,pad=0.)[0]
                else:
                    q=convert(arms,init,a,mode=='batch')
                dt=process_time()-tic
                elapsed=perf_counter()-wall
                out[mode]=dict(cpu_ms=dt*1000,wall_ms=elapsed*1000,**metrics(arms,a,q))
            rows.append(out)
            if len(rows)%20==0:print(len(rows),flush=True)
    med={m:{k:median(r[m][k] for r in rows)for k in rows[0][m]}for m in modes}
    save(OUT/'bench160.json',dict(count=len(rows),median=med,windows=rows))
    print(med)

if __name__=='__main__':
    run()
