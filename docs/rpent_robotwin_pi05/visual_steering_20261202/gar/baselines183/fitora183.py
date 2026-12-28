"""Fit the Ora head and then start a *new* RT2 episode, in separate processes."""
import subprocess,sys,os,json
from pathlib import Path
from agent import worker_env,options
def main():
    p=options()
    p.add_argument('--save',type=Path,required=True)
    p.add_argument('--rank',type=int,required=True)
    p.add_argument('--examples',nargs='+',type=Path,required=True)
    a=p.parse_args()
    assert a.live and a.model=='ora'
    here=Path(__file__).resolve().parent
    env=worker_env(a)
    cmd=[a.python,'-Bu',here/'readout.py',a.prefix/'models/ora',a.save,*a.examples,'--rank',a.rank]
    subprocess.run(cmd,env=env,stdin=subprocess.DEVNULL,check=True)
    meta=json.loads((a.save/'fit.json').read_bytes())
    assert meta['best_margin']>0 and meta['num_frozen']>0
    cmd=[sys.executable,'-Bu',here/'oralive.py',*sys.argv[1:sys.argv.index('--save')],'--readout',a.save/'policy.pt']
    subprocess.run(cmd,stdin=subprocess.DEVNULL,check=True)
if __name__=='__main__':main()
