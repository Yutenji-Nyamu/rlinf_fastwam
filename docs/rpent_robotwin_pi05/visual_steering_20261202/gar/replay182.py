"""Exercise the real isolated drawer preview RPC on stored rollout prefixes after deployment."""
from world182 import *
from pathlib import Path
import subprocess
G=M.parent
E=G/'eval182ext'
sys.path[:0]=[str(E),str(G/'native141'),str(M)]
def run(src):
    from cabinet_collect113 import cpu_env
    from reactive142 import DOC
    env=cpu_env()
    env['PYTHONPATH']=os.pathsep.join([str(E),str(DOC),env['PYTHONPATH']])
    out=[]
    cmd=[sys.executable,'-Bu']
    if '--lean'in sys.argv:
        cmd+=['-c',"import sys,runpy;from sim_cpu79 import prepare_physics;prepare_physics();runpy.run_path(sys.argv[1],run_name='__main__')"]
    start=time.monotonic()
    with subprocess.Popen([*cmd,E/'reactive142.py'],cwd=G.parents[2]/'rpent',env=env,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)as p:
        for path in sorted(src.glob('*/tape.npz'))[:4]:
            d=np.load(path);seed=int(path.parent.name)
            r=[json.loads(s)for s in (path.parent/'reaction.jsonl').read_text().splitlines()]
            for i,f in enumerate(r):
                t=f['start']
                quick=d['proposal'][i][:700-t]
                data=dict(seed=seed,reset=not i,past=d['commands'][:t].tolist(),xyz=d['world'][t].reshape(-1).tolist(),proposal=quick.tolist())
                print(json.dumps(data),file=p.stdin,flush=True)
                reply=json.loads(p.stdout.readline())
                assert 'error' not in reply,reply
                a=reply['decision']
                assert abs(a.get('preview_error',0))<=1e-5
                out.append(dict(seed=seed,j=t,proposal=len(quick),cut=a.get('cut'),route=a.get('route'),error=a.get('preview_error')))
                print(out[-1],round(time.monotonic()-start,2),flush=True)
        p.stdin.close();p.wait(timeout=40)
    assert len(out)>=3
    if '--lean'in sys.argv:
        assert out==read(A/'drawer-rpc.json')
        write(A/'drawer-rpc-lean.json',out)
    else:write(A/'drawer-rpc.json',out)
if __name__=='__main__':run(Path(sys.argv[1]))
