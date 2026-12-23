from run152 import M,ENV,B,PY
import subprocess
subprocess.run([PY,'-Bu',M/'eval159.py','plan'],cwd=B,env=dict(ENV,CUDA_VISIBLE_DEVICES=''),check=True)
