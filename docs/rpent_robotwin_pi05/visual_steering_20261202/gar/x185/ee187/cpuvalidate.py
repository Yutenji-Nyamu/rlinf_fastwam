"""Verify binary loading and alias identity in separate AP processes without visible devices."""
from pathlib import Path
import subprocess,sys,os,concurrent.futures,json,time
D=Path(__file__).resolve().parent
def check(family,k):
    e=dict(os.environ,EE187_FAMILY=family,CUDA_VISIBLE_DEVICES='')
    z=subprocess.run([sys.executable,'-Bu',str(D/'check187.py'),'load',k],env=e,cwd=D,
                     capture_output=True,text=True,check=False)
    print(family,k,z.returncode,z.stdout[-220:],z.stderr[-240:],flush=True)
    assert z.returncode==0
    return z.stdout.strip().splitlines()[-1]
if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    for family in ('ap','jit'):
        for _ in range(140):
            if (D/family/'fixed.json').exists() and (D/family/'stock.json').exists():break
            time.sleep(1)
        else:raise TimeoutError(family)
        with concurrent.futures.ThreadPoolExecutor(2)as th:
            values=list(th.map(lambda v:check(family,v),('stock','fixed')))
        (D/family/'cpu-ready.json').write_text(json.dumps(values))
