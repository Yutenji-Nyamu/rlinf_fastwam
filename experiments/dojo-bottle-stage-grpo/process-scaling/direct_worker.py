"""Fixed actions, live cameras and poses; repeated render at the final identical physical state."""
from pathlib import Path
import json, os
import numpy as np

def run(loop,box):
    import carb
    from utils.transformer import calc_polygon
    from bottle_geometry import static_box_reader,reuse_bottom
    from worker_probe import write
    case=json.loads((box/"case.json").read_text())
    tape=Path(os.environ.get("DOJO_BENCH_TAPE",box.parents[2]/"dojo-perf-ab56/tape.npz"))
    with np.load(tape) as f:
        ix=[0,8,16,24];ids=f["layouts"][ix].tolist();actions=f["actions"][ix,:200].copy()
    packet=loop.reset(dict(mode="eval",group_size=1,layout_ids=ids,request_id=2026112911))
    env=loop.env;manager=env.reward_manager;parser=manager.func_parser
    boxes=static_box_reader(parser.layout_manager)
    parser.is_A_on_B_bottom=lambda args:reuse_bottom(parser,args,calc_polygon,boxes)
    samples={"tape":actions}
    def frame(label,obs):
        for key in ("main_images","wrist_images","states"):
            samples[label+"-"+key]=np.array(obs[key],copy=True)
        poses=[]
        for i in range(loop.n):
            rows=[]
            for part in ("bottle0","bottle1","bottle2","bottle3","dustbin"):
                pos,rot=parser.layout_manager.get_instance_pose(env_idx=i,label=part)
                rows.append(np.r_[np.asarray(pos).ravel()[:3],np.asarray(rot).ravel()[:4]])
            poses.append(rows)
        samples[label+"-poses"]=np.array(poses)
        samples[label+"-counts"]=np.asarray(env.take_action_cnt[:loop.n]).copy()
    frame("0",packet["obs"])
    for step in (0,50,100,150):
        out=loop.step(dict(mode="eval",actions=actions[:,step:step+50],capture_every_action=False))
        frame(str(step+50),out["obs"])
        for key in ("terminations","truncations","rewards"):
            samples[f"{step+50}-{key}"]=out[key]
    for n in range(1,4):
        obs=loop.observations()
        if n in (1,3):frame("still"+str(n),obs)
    np.savez_compressed(box/"inputs.npz",**samples)
    settings=carb.settings.get_settings()
    write(box/"result.json",dict(variant=case["variant"],layouts=packet["audit"]["layout_ids"],layout_digests=packet["audit"]["layouts"],prompts=list(packet["obs"]["task_descriptions"]),bottles=[loop.bottles.episode(i) for i in range(loop.n)],gpu=case["gpu"],fabric=settings.get("/physics/fabricEnabled"),update_usd=settings.get("/physics/updateToUsd"),render=loop.cfg["eval_renderer"]))
