import sys,subprocess,os
from pathlib import Path
W=Path(__file__).resolve().parent;R=W.parent/'work187'
sys.path.insert(0,str(R))
import deck187 as d
from production185 import PY,B
from midwatch187 import D,CK,T
assert os.environ['CUDA_VISIBLE_DEVICES']==''
e=dict(d.env(''),GAR_PROBE_STEP="81000",MKL_NUM_THREADS='4',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
for file,args in [('weightmass189',[]),('reweight189',[D,CK,T,R.parent/'pi185'])]:
    if not args or (CK/'checkpoints/global_step_81000/size_complete.json').exists():
        with (W/(file+'.log')).open('ab')as log:
            p=subprocess.run(['nice','-n','15',PY,'-Bu',W/(file+'.py'),*args],cwd=B,env=e,stdout=log,stderr=log)
        print(file,p.returncode,flush=True)
