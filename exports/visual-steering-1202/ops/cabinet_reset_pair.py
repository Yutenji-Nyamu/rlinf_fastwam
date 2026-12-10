"""Compare the complete official cabinet action sequence with both reset paths."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from size_official_cohort import B, read, save


def rollout(root, mode):
    import numpy as np
    from robotwin.envs import vector_env
    from size_eval_episode import Episode, Pi05VLAClient, points
    manifest=root/"reset-pair-manifest.json"
    bank=read(root/"manifest.json")
    bank["runtime_sources"]={"vector_env":hashlib.sha256(Path(vector_env.__file__).read_bytes()).hexdigest()}
    save(manifest,bank)
    seed=bank["seeds"][0]
    Pi05VLAClient.validate_contract=lambda self: None
    args=SimpleNamespace(condition="A",output=root/mode,checkpoint="reset-test",policy_endpoint="http://127.0.0.1:1",
                         instruction_manifest=manifest,screened_reset=(mode=="reuse"))
    start=time.monotonic()
    ep=Episode(args,seed)
    setup=time.monotonic()-start
    state,rgb=hashlib.sha256(),hashlib.sha256()
    def observation():
        obs,_=ep.observe()
        for cam in ("head","left_wrist","right_wrist"):rgb.update(obs["views"][cam]["rgb"].tobytes())
    actions=np.load(root/"reference-actions.npy",allow_pickle=False)
    for i,action in enumerate(actions):
        if i%50==0:observation()
        ep.task.take_action(action.astype(np.float64),action_type="qpos")
        robot=ep.env._robot_state(ep.sub)
        for item in (robot["qpos_target14"],robot["left_tcp_pose"],robot["right_tcp_pose"],points(ep.task)):
            state.update(np.asarray(item).tobytes())
        state.update(bytes([bool(ep.task.eval_success)]))
        if ep.task.eval_success:break
    print("terminal observed at",i+1,bool(ep.task.eval_success),flush=True)
    observation()
    result=dict(seed=seed,steps=i+1,success=bool(ep.task.eval_success),state=state.hexdigest(),rgb=rgb.hexdigest(),
                actions_sha=hashlib.sha256(actions[:i+1].tobytes()).hexdigest(),seconds=setup)
    save(root/(mode+"-receipt.json"),result)
    print("wrote",mode,flush=True)
    ep.env.offload(clear_cache=True)
    print("offloaded",mode,flush=True)


def compare(root):
    rows=[]
    for mode in ("native","reuse"):
        subprocess.run([sys.executable,"-X","faulthandler","-Bu",__file__,str(root),mode],check=True)
        rows.append(read(root/(mode+"-receipt.json")))
    different=[k for k in rows[0] if k!="seconds" and rows[0][k]!=rows[1][k]]
    result=dict(equivalent=not different,native=rows[0],reuse=rows[1],different=different)
    save(B/"public/cabinet-reset-pair.json",result)
    if not different and rows[1]["seconds"]<rows[0]["seconds"]:
        save(B/"size-ranking-1207/cabinet-screened-reset-verified.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    if len(sys.argv)==2:compare(Path(sys.argv[1]))
    else:
        rollout(Path(sys.argv[1]),sys.argv[2])
        os._exit(0)
