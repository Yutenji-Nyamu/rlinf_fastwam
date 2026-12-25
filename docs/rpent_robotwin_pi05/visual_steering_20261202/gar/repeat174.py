from pathlib import Path
import os,sys,subprocess
M=Path(__file__).resolve().parent
G=M.parent
B=G.parents[2]
W=G/'handoff174'
if len(sys.argv)==1:
    import runmaterial147 as host
    env=host.env.copy()
    env['PYTHONPATH']=str(G/'eval174ext')+os.pathsep+env['PYTHONPATH']
    sys.exit(subprocess.call([host.AP,'-Bu',__file__,'test'],env=env,cwd=B/'rpent'))
from cabinet_collect113 import cpu_env
import json, numpy as np
from descent174 import descent
root=G/'handoff170/style-selection159/rollouts'
reports=[]
def probe(step,ch,seed,t):
    d=next(root.glob(f'style{ch}-*-reactive-{step}-*'))/'formal/A'/f'seed-{seed}'
    origin=np.array(json.loads((d/'initial.json').read_bytes())['xyz']).ravel()
    with np.load(d/'executed142.npz') as z:
        commands=z['issued14']
        states=np.c_[z['object_xyz'],z['drawer_xyz'],z['left_tcp_xyz'],z['right_tcp_xyz'],z['grip']]
    xyz=states[t-1,:6] if t else origin
    msg=dict(reset=True,seed=seed,past=commands[:t].tolist(),xyz=xyz.tolist(),proposal=commands[t:t+100].tolist())
    cfg=cpu_env()
    for name in ['eval174ext']:
        folder=G/name
        cfg['PYTHONPATH']=os.pathsep.join([str(folder),str(B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'),cfg['PYTHONPATH']])
        assert cfg['CUDA_VISIBLE_DEVICES']==''
        proc=subprocess.run([sys.executable,'-Bu',str(folder/'reactive142.py')],cwd=B/'rpent',env=cfg,input=json.dumps(msg)+'\n',text=True,stdout=subprocess.PIPE,timeout=160)
        assert proc.stdout.strip(),proc.returncode
        r=json.loads(proc.stdout.splitlines()[-1])
        assert 'error'not in r,r
        dec=r['decision']
        assert 0<=dec['cut']-t<=len(msg['proposal'])
        assert all(1<=e['slot']<=100 for e in r['goals'])
        row=dict(seed=seed,weight=step,ch=ch,t=t,n=len(msg['proposal']),reason=dec['reason'],route=dec['route'],cut=dec['cut'],goals=len(r['goals']),error=dec['preview_error'])
        print('TEST174',row,flush=True)
        reports.append(row)
if __name__=='__main__':
    controls=[(100000,8,426,200),(100000,8,940,200),(93000,6,924,0),(93000,6,563,200),(93000,6,1471,163),(100000,8,1692,200),(100000,8,562,0),(93000,6,1681,100)]
    items=[(d['step'],d['ch'],d['seed'],0)for d in json.loads((W/'risks174.json').read_bytes())['empty']]
    cases=[(100000,8,1681,0),*controls]+[i for i in items if i!=(100000,8,1681,0)]
    for spec in cases:
        probe(*spec)
        (W/'second174.json').write_text(json.dumps(reports))
