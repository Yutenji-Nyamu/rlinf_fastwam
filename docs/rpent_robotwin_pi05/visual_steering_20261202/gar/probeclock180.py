"""Replay the recorded proposal with the reference clock restored in a private copy."""
from pathlib import Path
import os,sys,subprocess,json,shutil,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
M=Path(__file__).resolve().parent
G=M.parent
B=G.parents[2]
W=G/'handoff174'
P=M/'round180'
D=P/'clock'
if len(sys.argv)==1:
    import runmaterial147 as host
    os.nice(12)
    D.mkdir(exist_ok=True)
    for f in (G/'eval174ext').iterdir():
        if f.suffix in {'.py','.json'}:shutil.copyfile(f,D/f.name)
    shutil.copyfile(G/'eval143/eval142clock.npz',D/'eval142clock.npz')
    env=host.env.copy()
    env['PYTHONPATH']=os.pathsep.join(map(str,[D,G/'eval174ext',G/'native141',env['PYTHONPATH']]))
    sys.exit(subprocess.call([host.AP,'-Bu',__file__,'test'],env=env,cwd=B/'rpent'))
from cabinet_collect113 import cpu_env
def test(d):
    origin=np.array(json.loads((d/'initial.json').read_bytes())['xyz']).ravel()
    with np.load(d/'input-0000.npz')as ref:
        proposal=ref['actions']
    msg=dict(reset=True,seed=1895,past=[],xyz=origin.tolist(),proposal=proposal.tolist())
    cfg=cpu_env()
    cfg['PYTHONPATH']=os.pathsep.join(map(str,[D,G/'eval174ext',G/'native141',B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar',cfg['PYTHONPATH']]))
    assert cfg['CUDA_VISIBLE_DEVICES']==''
    proc=subprocess.run([sys.executable,'-Bu',str(D/'reactive142.py')],cwd=B/'rpent',env=cfg,input=json.dumps(msg)+'\n',capture_output=True,text=True,timeout=145)
    assert proc.stdout.strip(),proc.stderr[-490:]
    r=json.loads(proc.stdout.splitlines()[-1])
    assert 'error'not in r,str(r)[-600:]
    x=r['decision']
    return dict(case=d.parents[2].name,cut=x['cut'],reason=x['reason'],route=x['route'],goals=len(r['goals']),error=x['preview_error'])
cases=sorted((W/'style-selection159/rollouts').glob('style*-*/formal/A/seed-1895'))
print('found',len(cases))
assert len(cases)==12
with ThreadPoolExecutor(4)as pool:rows=list(pool.map(test,cases))
print(rows)
(P/'clock180.json').write_text(json.dumps(rows,indent=1))
