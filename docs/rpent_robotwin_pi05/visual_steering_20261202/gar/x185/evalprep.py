"""Reproducible private EE overlay of the verified 182 rollout. Never edits a shared runtime."""
from pathlib import Path
import hashlib, json, os, shutil
X = Path(__file__).resolve().parent
M, G = X.parent, X.parents[1]
A, E, R = M/'five182', G/'eval182ext', M/'baseline183'
D = X/'evalext'
def edit(code, old, new, count=1):
    if code.count(old) != count:
        raise ValueError(('182 revision mismatch',old,code.count(old),count))
    return code.replace(old,new)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def stage():
    D.mkdir(exist_ok=True)
    assert D.resolve() == D
    def emit(dest, source, text):
        compile(text,dest,'exec')
        file=D/dest
        if not file.is_file() or file.read_text()!=text:
            temp=file.with_suffix('.tmp')
            temp.write_text(text)
            temp.replace(file)
        source_hash[source.name] = sha(source)
        deployed[dest] = sha(file)
    source_hash, deployed = {}, {}
    for asset in ('eval142clock.npz','calibration119.json'):
        if asset.endswith('npz'):
            assert sha(E/asset)=='3b9a483b2fb90b37d6c879fc71b4fbc5f7ec4ad1b1e4c9cc34e02e44a4630f40'
        shutil.copyfile(E/asset,D/asset)
        deployed[asset]=source_hash[asset]=sha(E/asset)
    # Drawer: live actions, preview, and prefix replay all take 16D EE commands.
    # Recovery planning intentionally stays in its native joint space; guidance is
    # transformed via the same FK used for training immediately before prediction.
    src=E/'reactive142.py'
    s=src.read_text()
    s=edit(s,'ROOT=HERE.parents[3]',"ROOT=HERE.parents[5]")
    s=edit(s,"[str(HERE),str(DOC),cfg['PYTHONPATH']]",
           "[str(HERE),str(HERE.parents[2]/'eval182ext'),str(HERE.parents[1]),str(HERE.parents[2]/'native141'),str(DOC),cfg['PYTHONPATH']]")
    s=edit(s,"action_type='qpos'","action_type='ee'",3)
    s=edit(s,"a.shape!=(14,)","a.shape!=(16,)")
    s=edit(s,"q.shape[1]!=14","q.shape[1]!=16")
    s=edit(s,"reshape(-1,14)","reshape(-1,16)")
    # The decision functions inspect gripper opening at joint index 6. The
    # controller expects -1/+1, the decision functions use the clipped [0,1] value.
    s=edit(s,"def preview(q):","def preview(_):\n            q=proposal")
    s=edit(s,"row=route(np.asarray(self.history),proposal,preview,simulate,force=force)",
           "jaw=np.zeros((len(proposal),14));jaw[:,[6,13]]=proposal[:,[7,15]].clip(0,1)\n"
           "        row=route(np.asarray(self.history),jaw,preview,simulate,force=force)")
    s=edit(s,'proposal[:len(self.history)-t-1]','jaw[:len(self.history)-t-1]')
    s=edit(s,"q=proposal[cut-t].copy()","q=np.zeros(14)")  # only goal is left jaw, offset 6
    s=edit(s,"alternative=reaxis(self,empty,proposal[-1],row)",
           "alternative=reaxis(self,empty,np.array(self.ep.env._robot_state(self.ep.sub)['qpos_target14']),row)")
    s=edit(s,"self.planner156.apply(ep.task)",
           "self.planner156.apply(ep.task)\n        from evalsolver import child\n        child(ep.task,pipe,sys.stdin)")
    s=edit(s,"return json.loads(line)","from evalsolver import response\n        return response(self.task,line,self.proc)")
    solver=X/'evalsolver.py'
    emit(solver.name,solver,solver.read_text())
    emit(src.name,src,s)
    src=E/'verify148.py'
    s=edit(src.read_text(),"(self.horizon,14)","(self.horizon,16)")
    s=edit(s,"action_type='qpos'","action_type='ee'")
    s=edit(s,'jaw=q[:len(states),6]','jaw=q[:len(states),7].clip(0,1)')
    emit(src.name,src,s)
    src=E/'decision182.py'
    s=edit(src.read_text(),'if rejected(route,q):','if rejected(route,np.insert(q,6,q[:,7].clip(0,1),axis=1)):')
    s=edit(s,'float(q[11,6])','float(q[11,7].clip(0,1))')
    emit(src.name,src,s)
    # Four tasks: the accepted preview is the executed trajectory, retaining
    # the exact scene and renderer. The alternative replays the same EE prefix.
    src=A/'preview182.py'
    s=edit(src.read_text(),"action_type='qpos'","action_type='ee'",2)
    s=edit(s,"reshape(-1,14)","reshape(-1,16)")
    s=edit(s,'np.empty((0,14))','np.empty((0,16))')
    s=edit(s,"sys.path[:0]=[str(G/'eval182ext')","sys.path[:0]=[str(Path(__file__).resolve().parent),str(G/'eval182ext')")
    emit(src.name,src,s)
    src=A/'branch182.py'
    emit(src.name,src,edit(src.read_text(),"action_type='qpos'","action_type='ee'"))
    src=A/'rollout182.py'
    s=src.read_text()
    start=s.index('def pack(')
    end=s.index('class Tracer:',start)
    s=s[:start]+'''def pack(ep,images,text,given):
    ee,_=read_ee(ep.task)
    if given:ee[:,:7]=np.asarray(given[-1]).reshape(2,8)[:,:7]
    return dict(images=images,text=text,ee=ee.reshape(16))
'''+s[end:]
    s=edit(s,"from world182 import *",
           "import sys\nfrom pathlib import Path\n"
           "X=Path(__file__).resolve().parents[1]\n"
           "sys.path[:0]=[str(X),str(X.parent/'five182'),str(X.parent/'baseline183')]\n"
           "from world182 import *\nfrom rtcase import state as read_ee\nfrom inferrpc import Client")
    s=edit(s,"(E,G/'native141',A,M,B/'ops')","(X/'evalext',E,G/'native141',A,M,B/'ops')")
    s=edit(s,"pack(ep,img,row['text'])","pack(ep,img,row['text'],given)")
    s=edit(s,"q.shape==(160,14)","q.shape==(160,16)")
    s=edit(s,"self.raw=[]","self.raw=[];self.network=[];self.inputs=[]")
    s=edit(s,"self.raw.append(q.copy())",
           "self.raw.append(q.copy());self.network.append(r['x20']);self.inputs.append(packed['ee'].copy())")
    s=edit(s,"raw=client.raw,","raw=client.raw,outputs20=client.network,inputs16=client.inputs,")
    s=edit(s,"if not ep.t:ctrl=","reactive=Path(job['out']).name=='reactive'\n    if reactive and not ep.t:ctrl=")
    s=edit(s,"if reactive and not ep.t:ctrl=",
           "if reactive and not ep.t:\n        from evalsolver import parent\n        parent(task)\n        ctrl=")
    s=edit(s,"keep=link is True","keep=reactive and link is True")
    s=edit(s,"else:choose_req,r,act,accept=choose(ep,link,given,req,packed,r,act)",
           "elif reactive:choose_req,r,act,accept=choose(ep,link,given,req,packed,r,act)\n"
           "            else:choose_req=req")
    s=edit(s,"action_type='qpos'","action_type='ee'")
    s=edit(s,"success=bool(task.eval_success)\n        state_array",
           "success=bool(task.eval_success)\n        for _ in range(200):task.scene.step()\n"
           "        stable=bool(task.check_success())\n        state_array")
    s=edit(s,"result=dict(seed=ep.seed","result=dict(stable=stable,settle=200,reactive=reactive,space='ee',seed=ep.seed")
    s=edit(s,"enable();contract()","enable()")
    s=edit(s,"client=Pi05VLAClient(HttpRpcClient('http://127.0.0.1:'+str(58200+card+route['offset'])))\n        client.validate_contract()",
           "client=Client(card,route['revision'])")
    s=edit(s,"use=bool(t and 'scores' in queue.parts and proof.is_file() and t in read(proof)['allow'])",
           "use=bool(t and proof.is_file() and t in read(proof)['allow'])")
    emit('evalworker.py',src,s)
    manifest=dict(base=source_hash,installed=deployed)
    (D/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest

if __name__=='__main__':
    print(stage())
