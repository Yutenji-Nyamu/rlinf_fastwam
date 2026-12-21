"""Build a physical reference from the 34 official episodes with matching origins only."""
from cabinet_preview75 import api
from cabinet_slots import handle_position
import base64, io, numpy as np, os, gc, contextlib, json

def play(sim, seed, commands):
    ep=sim['restore'](seed)
    task=ep.task
    probe=sim['touched'](task,[task.object,task.cabinet])
    records=[]
    for i,cmd in enumerate(commands):
        if i: task.take_action(cmd.astype(np.float64),action_type='qpos')
        st=ep.env._robot_state(ep.sub)
        bits=probe()
        records.append(np.r_[sim['points'](task).ravel(),st['left_tcp_pose'][:3],
                            st['right_tcp_pose'][:3],st['left_gripper'],st['right_gripper'],
                            handle_position(task),bits[0,0],bits[1,1]])
        if task.eval_success:break
    assert task.eval_success and len(records)>200,(seed,len(records))
    return np.asarray(records,np.float32)

if __name__=='__main__':
    # Pass a stream "batch" of (seed,episode,base64 NPY) triples. Row zero is the reset state.
    import sys
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    sim=api()
    for seed,i,b in batch:
        actions=np.load(io.BytesIO(base64.b64decode(b)),allow_pickle=False)
        with contextlib.redirect_stdout(io.StringIO()):
            rows=play(sim,seed,actions)
        f=io.BytesIO()
        np.savez_compressed(f,a=rows)
        print("T139 "+json.dumps([i,base64.b64encode(f.getvalue()).decode()]),flush=True)
        gc.collect()
    os._exit(0)
