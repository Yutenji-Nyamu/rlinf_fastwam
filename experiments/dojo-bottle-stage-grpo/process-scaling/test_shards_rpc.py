"""Exercise the production socket, row order, completed-wave log and train-to-eval handoff on CPU."""
from multiprocessing.connection import Client, Listener
from pathlib import Path
from tempfile import TemporaryDirectory
import json, os, subprocess, sys, time
import numpy as np
from native_shards import append, launch_if_requested, write_json

def fake(cfg):
    size=cfg["num_envs"]
    dest=Path(cfg["output"])
    ids=[]
    with Listener(cfg["socket"],family="AF_UNIX",authkey=Path(cfg["authkey"]).read_bytes()) as sock:
        while True:
            with sock.accept() as conn:
                msg=conn.recv()
                op=msg["op"]
                if op=="close":
                    conn.send(dict(ok=True,value=None))
                    return
                if op=="describe":
                    value={"pools":{"train":20,"eval":18},"num_envs":size}
                else:
                    if op=="reset":ids=msg["layout_ids"]
                    obs=dict(states=np.repeat(np.asarray(ids)[:,None],14,axis=1),task_descriptions=[str(k) for k in ids],extra_view_images=None)
                    if op=="reset":
                        value=dict(obs=obs,audit=dict(layout_ids=ids,layouts=ids,registered_success_conditions=[1]*size,physical_reset_replacements=[]))
                    else:
                        a=msg["actions"]
                        terminal=np.zeros(a.shape[:2],bool);terminal[:,-1]=True
                        value=dict(obs=obs,rewards=a[:,:,0],terminations=terminal,truncations=~np.ones_like(terminal),counts=[50]*size,success=np.ones(size,bool),trial_seconds=1.,trial_profile={})
                        append(dest/"completed-waves.jsonl",dict(time=time.time(),rows=[dict(layout=i,success=True,actions=50) for i in ids]))
                        append(dest/"timing.jsonl",dict(time=time.time(),action_seconds=1.,observation_seconds=.2,event="wave_complete"))
                conn.send(dict(ok=True,value=value))

def test():
    with TemporaryDirectory() as tmp:
        root=Path(tmp);out=root/"native-g5";out.mkdir()
        key=root/"key";key.write_bytes(os.urandom(32))
        cfg=dict(gpu=5,num_envs=32,output=str(out),socket=str(root/"public.sock"),authkey=str(key),train_sim_processes=6,training_wave_actions=50,device_view={"uuid":"cpu-fixture"})
        write_json(root/"config.json",cfg);write_json(out/"next-mode.json","train")
        env=dict(os.environ,DOJO_GRPO_NATIVE_CONFIG=str(root/"config.json"),DOJO_PRIVATE_GPU_VIEW="cpu-fixture")
        proc=subprocess.Popen([sys.executable,"-B",__file__,"--num_envs","32","--port","50000","--kit_args","test"],env=env)
        try:
            def rpc(op,**fields):
                end=time.monotonic()+20
                while True:
                    try:c=Client(cfg["socket"],family="AF_UNIX",authkey=key.read_bytes());break
                    except (FileNotFoundError,ConnectionRefusedError):
                        if proc.poll() is not None or time.monotonic()>end:raise
                        time.sleep(.05)
                with c:
                    c.send(dict(op=op,**fields))
                    if not c.poll(10):raise TimeoutError(op)
                    return c.recv()
            assert rpc("describe",mode="train")["value"]["num_envs"]==32
            ids=np.repeat([0,2,9,11],8).tolist()
            reset=rpc("reset",mode="train",layout_ids=ids,group_size=8,request_id=123)["value"]
            assert reset["audit"]["layout_ids"]==ids
            actions=np.arange(32*50*14,dtype=np.float32).reshape(32,50,14)
            stepped=rpc("step",mode="train",actions=actions)["value"]
            assert np.array_equal(stepped["rewards"],actions[:,:,0])
            rows=json.loads((out/"completed-waves.jsonl").read_text())["rows"]
            assert [r["layout"] for r in rows]==ids
            assert rpc("reset",mode="eval",layout_ids=list(range(16)),group_size=1,request_id=124)["restart_native"]
            assert proc.wait(10)==75 and json.loads((out/"next-mode.json").read_text())=="eval"
        finally:
            if proc.poll() is None:proc.terminate();proc.wait(10)
        print(json.dumps(dict(real_socket=True,ordered_episode_receipt=True,train_to_original_eval=True)))

if __name__=="__main__":
    if "--num_envs" in sys.argv:
        c=json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_text())
        launch_if_requested(c,Path(__file__).resolve())
        fake(c)
    else:test()
