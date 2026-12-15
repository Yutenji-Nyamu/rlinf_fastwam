"""Short experiments on the assigned pair. Return to the existing queue on exit."""
import subprocess,sys,time
from pathlib import Path
root=Path(sys.argv[1])
B=root.parents[2]
sys.path[:0]=[str(root/'src'),str(B/'ops'),str(B/'inference'),str(B/'data')]
import cabinet_recenter_teacher as t
t.batch({i:{} for i in t.CANDIDATES})
for name in ('sim_bench61','sim_retry61','sim_dojo61','sim_finish61'):
    path=root/'src'/(name+'.py')
    if path.exists():
        print(time.ctime(),name,flush=True)
        subprocess.run([sys.executable,'-Bu',str(path),str(root)],cwd=B,check=True)
