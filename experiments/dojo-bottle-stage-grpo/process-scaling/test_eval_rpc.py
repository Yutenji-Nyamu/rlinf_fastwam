"""Run native 2x8 evaluation and handoff over the existing socket fixture (CPU only)."""
import json, os, subprocess, sys, tempfile, time
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
from native_shards import launch_if_requested,write_json
from test_shards_rpc import fake

def test_evaluation(renderer):
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp); dest=root/"native-g5"; dest.mkdir()
        keypath=root/"key"; keypath.write_bytes(os.urandom(24))
        cfg=dict(gpu=5,num_envs=32,train_sim_processes=4,eval_sim_processes=2,eval_envs_per_card=16,eval_renderer=renderer,training_wave_actions=50,device_view={"uuid":"cpu-fixture"},socket=str(root/"sim.sock"),output=str(dest),authkey=str(keypath))
        config=root/"config.json"; write_json(config,cfg); write_json(dest/"next-mode.json","eval")
        env=dict(os.environ,DOJO_GRPO_NATIVE_CONFIG=str(config),DOJO_PRIVATE_GPU_VIEW="cpu-fixture")
        proc=subprocess.Popen([sys.executable,"-B",__file__,"--num_envs","32","--port","50000","--kit_args","test"],env=env)
        try:
            def rpc(op,mode="eval",**fields):
                deadline=time.monotonic()+20
                while True:
                    try:c=Client(cfg["socket"],family="AF_UNIX",authkey=keypath.read_bytes());break
                    except (FileNotFoundError,ConnectionRefusedError):
                        if proc.poll() is not None or time.monotonic()>deadline:raise
                        time.sleep(.05)
                with c:
                    c.send(dict(op=op,mode=mode,**fields))
                    assert c.poll(10)
                    return c.recv()
            assert rpc("describe")["value"]["num_envs"]==16
            ids=list(range(16))
            reset=rpc("reset",group_size=1,layout_ids=ids,request_id=3)["value"]
            assert reset["audit"]["layout_ids"]==ids and reset["audit"]["mode"]=="eval"
            act=np.arange(16*50*14,dtype=np.float32).reshape(16,50,14)
            value=rpc("step",actions=act)["value"]
            assert np.array_equal(value["rewards"],act[:,:,0])
            receipt=json.loads((dest/"completed-waves.jsonl").read_text())
            assert [r["layout"] for r in receipt["rows"]]==ids and receipt["renderer"]==renderer and receipt["mode"]=="eval"
            assert rpc("reset","train",layout_ids=[0]*32,group_size=8,request_id=4)["restart_native"]
            assert proc.wait(10)==75 and json.loads((dest/"next-mode.json").read_text())=="train"
        finally:
            if proc.poll() is None:proc.terminate();proc.wait(10)
        if renderer=="native":
            return
        linked = root/"linked-child"
        child_code='from pathlib import Path; import os,sys,time; from native_shards import launch_if_requested; launch_if_requested({"train_sim_processes":1,"output":"."},None); Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)'
        parent_code='import os,subprocess,sys; env=dict(os.environ,DOJO_SHARD_PARENT_PID=str(os.getpid())); p=subprocess.Popen([sys.executable,"-Bc",sys.argv[1],sys.argv[2]],env=env);p.wait()'
        supervisor=subprocess.Popen([sys.executable,"-Bc",parent_code,child_code,str(linked)])
        try:
            until=time.monotonic()+15
            while not linked.exists() and time.monotonic()<until:time.sleep(.05)
            status=Path("/proc")/linked.read_text()/"stat"
            supervisor.kill(); supervisor.wait(5)
            until=time.monotonic()+5
            while status.exists():
                try:state=status.read_text().rsplit(") ",1)[1].split()[0]
                except FileNotFoundError:break
                if state=="Z":break
                assert time.monotonic()<until, "An orphan simulation worker survived its supervisor"
                time.sleep(.05)
        finally:
            if supervisor.poll() is None:supervisor.kill();supervisor.wait()

if __name__=="__main__":
    if "--num_envs" in sys.argv:
        c=json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_text())
        launch_if_requested(c,Path(__file__).resolve());fake(c)
    else:
        for renderer in ("native","chunk"):test_evaluation(renderer)
        print(json.dumps(dict(fast_eval_native_socket=True,ordered_lanes=16,returned_to_training=True,child_exits_with_owner=True,renderers=["native","chunk"])))
