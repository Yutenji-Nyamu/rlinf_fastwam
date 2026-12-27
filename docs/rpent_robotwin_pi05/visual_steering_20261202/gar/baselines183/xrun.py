"""Frozen-bank X-VLA run. The model and simulator live in separate environments."""
import argparse, time,subprocess
from rtcase import *

class Policy:
    def __init__(self,a):
        env={k:v for k,v in os.environ.items() if k not in
             ('LD_PRELOAD','RLINF_OPENDW_GPU_SCOPE_MANIFEST','VK_DRIVER_FILES','VK_ICD_FILENAMES','PYTHONHOME')}
        env.update(PYTHONPATH=os.pathsep.join([str(a.overlay),str(a.source)]),HF_HUB_OFFLINE='1',
                   TOKENIZERS_PARALLELISM='false',HF_HOME=str(a.overlay.parent/'cache'))
        self.model=subprocess.Popen([a.python,'-Bu',Path(__file__).with_name('xpolicy.py'),
                   '--device','cuda:0','--source',a.source,'--weights',a.weights],
                   env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    def predict(self,obs,out,text,seed):
        msg={'input':str(obs),'output':str(out),'text':text,'noise':seed}
        print(json.dumps(msg),file=self.model.stdin,flush=True)
        for line in self.model.stdout:
            print('model',line.rstrip(),flush=True)
            if line.startswith('OK183 '):
                assert line.split()[1]==str(out)
                with np.load(out)as f:return f['action'],float(f['seconds'])
        raise RuntimeError('policy worker stopped')
    def close(self):
        self.model.stdin.close()
        try:self.model.wait(12)
        except subprocess.TimeoutExpired:self.model.terminate();self.model.wait(10)
def record(f,data):
    temp=f.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2))
    temp.replace(f)

def episode(b,seed,a,policy):
    start=time.time()
    row=b['by_seed'][str(seed)]
    prompt=row['text'] if a.instruction=='bank' else 'put object cabinet'
    folder=a.root/('seed-'+str(seed))
    folder.mkdir(parents=True,exist_ok=False)
    print('reset',seed,prompt,flush=True)
    ep=reset(b,seed)
    t=ep.task
    try:
        t.actor_pose=True
        rgb=view(t)
        frames=[rgb]
        diag=[report(t,ep)]
        calls=[];actions=[];wanted=None
        for i in range(10):
            ee,tcp=state(t)
            actual=ee.copy()
            if wanted is not None:ee[:,:7]=wanted
            stem='chunk%02d'%i
            obs=folder/(stem+'.input.npz')
            pred=folder/(stem+'.output.npz')
            np.savez_compressed(obs,rgb=rgb,ee=ee,measured=actual,tcp=tcp)
            noise=int.from_bytes(hashlib.sha256(f"{TASK}:{seed}:{i+1}".encode()).digest()[:8],"big")%(2**63-1)
            plan,secs=policy.predict(obs,pred,prompt,noise)
            assert plan.shape==(30,16) and np.isfinite(plan).all()
            calls.append(dict(start=len(actions),noise=noise,infer_s=round(secs,4)))
            for u in plan:
                t.take_action(u.copy(),action_type='ee')
                actions.append(u)
                wanted=u.reshape(2,8)[:,:7]
                rgb=view(t)
                frames.append(rgb);diag.append(report(t,ep))
                if t.eval_success or t.check_success() or len(actions)>=ep.limit or not t.actor_pose:break
            print('chunk',seed,i,len(actions),'elapsed',round(time.time()-start,1),
                  'diagnostic',diag[-1][-8:].round(3).tolist(),flush=True)
            if t.eval_success or t.check_success() or len(actions)>=ep.limit or not t.actor_pose:break
        success=bool(t.eval_success)
        direct=bool(t.check_success())
        for _ in range(200):t.scene.step()
        stable=bool(t.check_success())
        post=report(t,ep)
        assert len(actions)==t.take_action_cnt
        np.savez_compressed(folder/'control.npz',actions=np.stack(actions),diagnostic=np.stack(diag),post=post)
        np.savez_compressed(folder/'rgb.npz',rgb=np.stack(frames))
        result=dict(model='xvla',task=TASK,seed=seed,training_overlap=seed in b['training_scene_overlap'],
                    scene_bank=BANK_SHA,text=prompt,bank_text=row['text'],instruction=a.instruction,
                    controller='official-ee',views=['head','left','right'],domain=6,denoise=10,
                    n=len(actions),frames=len(frames),success=success,at_end=direct,stable=stable,
                    settle=200,checks=bool(t.actor_pose),calls=calls,wall_s=time.time()-start)
        record(folder/'result.json',result)
        print('RESULT',json.dumps(result),flush=True)
        return success and stable
    finally:released(ep)
def main():
    parser=argparse.ArgumentParser()
    for key in ('root','weights','source','overlay','python'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--instruction',choices=('bank','upstream'),required=True)
    parser.add_argument('seeds',nargs='+',type=int)
    a=parser.parse_args()
    from size_solver_cache import enable_if_verified
    enable_if_verified(Path(os.environ['SOLVER_CACHE_VERIFIED']))
    b=bank()
    policy=Policy(a)
    try:
        for seed in a.seeds:
            if episode(b,seed,a,policy):return
            gc.collect()
    finally:policy.close()
if __name__=='__main__':
    try:main();sys.stdout.flush();os._exit(0)
    except Exception:traceback.print_exc();sys.stderr.flush();os._exit(1)
