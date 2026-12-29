"""Run beside rollout182.py in five182. Shared GAR policy on loopback, one robot per process."""
from rollout182 import *
import base64, json, time, os, sys
from pathlib import Path
import numpy as np
from robots.robotwin.pi05 import Pi05VLAClient
from rpent.utils.rpc.http_rpc import HttpRpcClient
from size_solver_cache import enable
sys.path.insert(0,str(M/'baseline183'))
import review185, blindrun185
from agent_replay185 import convert

"""Report the same constraint after regeneration. Do not chase a moving 50% crossing."""
def feedback(act,last):
    out=[]
    if last:
        for e in last['edits']:
            if 'opening' in e:
                j=6 if e['arm']=='left' else 13
                s=e['slot']
                out.append(dict(slot=s,arm=e['arm'],target=e['opening'],nominal=round(float(act[s-1,j]),4),
                         after_6=round(float(act[min(159,s+5),j]),4)))
    return out

def put(path,obj):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,allow_nan=False,default=encode))
    tmp.replace(path)

def run(seed,out,port,auto):
    enable()
    contract()
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in (5,6)
    gpu=read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert gpu['physical_gpu']==int(os.environ['CUDA_VISIBLE_DEVICES']) and gpu['marker_path']==os.environ['LD_PRELOAD']
    name=tasks[0]
    os.environ['SIM_TWIN_TASK']=name
    client=Pi05VLAClient(HttpRpcClient('http://127.0.0.1:'+str(port)))
    client.validate_contract()
    bank=read(D/'tasks'/name/'bank.json')
    row=bank['by_seed'][str(seed)]
    arms=review185.load(blindrun185.BASE/'caseP1/card5/example-0/kinematics.npz')
    ep=scene(0,seed,row,bank)
    task=ep.task
    history=[];given=[];tracks=[trace(ep)]
    begin=now();seq=0;call=0
    try:
        while not task.eval_success and ep.step<ep.limit:
            view,img=camera_frame(task,task,True)
            intr,extr=[np.stack([view[k][f] for k in CAM])for f in ('intrinsic_cv','extrinsic_cv')]
            packed=pack(ep,img,row['text'])
            call+=1
            noise=int.from_bytes(hashlib.sha256(f"{name}:{seed}:{call}".encode()).digest()[:8],"big")%(2**63-1)
            goals=[];last='';error=None
            for version in range(1,10):
                tic=now()
                gar=dict(channel=5,budget=4,phase='repair' if goals else 'proposal',available=len(goals),goals=goals)
                req=dict(task=name,seed=seed,call=call,noise_seed=noise,gar=gar)
                result=client.predict(dict(packed,_collection_request=req))
                act=np.asarray(result['action'])
                assert result['request']==req and act.shape==(160,14) and np.isfinite(act).all()
                h=dict(start=ep.step,call=call,version=version,request=req,net=now()-tic,action_hash=hashlib.sha256(act.tobytes()).hexdigest())
                history.append(h)
                print('proposal',seq,ep.step,h['action_hash'],flush=True)
                folder=out/f'view-{seq:03d}'
                if auto:
                    np.save(out/f'action-{call}.npy',act)
                    break
                err=review185.render(folder,arms,row['text'],ep.step,img,trace(ep)[0],act,intr,extr)
                images=[base64.b64encode((folder/f).read_bytes()).decode()for f in review185.VIEWS]
                text=read(folder/'fast.json')[1]['content'][-1]['text'].replace('Draft v1.',f'Draft v{version}.')
                prompt=dict(images=images,context=review185.COMMON.replace('v1',f'v{version}'),plan=text,prior=last,issue=error,version=version,achieved=feedback(act,last))
                h['tcp_error']=err
                put(out/f'out-{seq:03d}.json',prompt)
                stop=time.monotonic()+540
                while not (out/f'in-{seq:03d}.json').exists():
                    if time.monotonic()>stop:raise TimeoutError('reviewer')
                    time.sleep(.1)
                ans=read(out/f'in-{seq:03d}.json')
                h['review']=ans
                seq+=1
                put(out/'trace.json',history)
                if ans['decision']=='accept' and not ans['edits']:break
                last=ans
                try:
                    assert ans['decision']=='edit' and 1<=len(ans['edits'])<=4
                    fields=blindrun185.guides(folder,'fast',ans['edits'],arms)
                    goals,_,_=convert('fast',fields)
                    for item in goals:item['role']='review_astra'
                    error=None
                except (AssertionError,ValueError,KeyError)as ex:error=str(ex) or 'Invalid edit'
            else:raise RuntimeError('no accepted version')
            with patch.object(task,'_update_render',lambda:None):
                for a in act:
                    task.take_action(np.array(a,dtype=np.float64),action_type='qpos')
                    ep.step+=1;given.append(a);tracks.append(trace(ep))
                    assert task.take_action_cnt==ep.step
                    if task.eval_success or ep.step>=ep.limit:break
        wall=now()-begin;ok=bool(task.eval_success)
        for _ in range(200):task.scene.step()
        hold=bool(task.check_success())
        s,w=zip(*tracks)
        np.savez_compressed(out/'executed.npz',commands=given,states=s,world=w)
        info=dict(seed=seed,auto=auto,steps=ep.step,success=ok,hold=hold,wall=wall,calls=seq,windows=call,history=history)
        put(out/'result.json',info)
        put(out/f'out-{seq:03d}.json',dict(done=True,steps=ep.step,success=ok,hold=hold,wall=wall,calls=seq,windows=call))
        print('DONE',ok,hold,ep.step,seq,flush=True)
    finally:close(ep)

if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4]=='auto')
