"""Paired camera experiment with a new physical reset for each observation."""
from pathlib import Path
import sys
here=Path(__file__).resolve()
src=here.with_name('start139.py').read_text().split('def controller(')[0]
def once(old,new):
    global src
    assert src.count(old)==1
    src=src.replace(old,new)
# Warm, new native and reused renderer see the exact same seed and initial pose.
once('seed = PAIRS[lane][int(j>0)]','seed = PAIRS[lane][1]')
once('result["rgb"] = list(map(digest,rgb))','''result["rgb"] = list(map(digest,rgb))
            if name=="warm": warm=rgb.copy()
            else: result["equals_warm"]=[bool(np.array_equal(x,y)) for x,y in zip(rgb,warm)]
            # Beyond the initial observation, replay the same first 50 actual teacher actions.
            if name in ("native","reuse"):
                sel=B/"size-ranking-1207/cabinet-priority/gar117/raw-selection"
                ref=json.loads((sel/"selected.json").read_bytes())
                case=sel/"rollouts"/ref["label"]/"formal/A"/f"seed-{seed}"
                with np.load(case/"input-0000.npz") as f: commands=f["actions"]
                assert commands.shape==(50,14)''')
once('        write(root/f"lane-{lane}-{name}.json", result)', '''            if name in ("native","reuse"):
                t=now()
                for a in commands:
                    ep.task.take_action(a.copy(),action_type="qpos")
                result["step_s"]=now()-t
                t=now()
                v2,_=ep.observe()
                result["step_observe_s"]=now()-t
                rgb2=np.stack([v2["views"][k]["rgb"] for k in ("head","left_wrist","right_wrist")])
                result["after_rgb"]=list(map(digest,rgb2))
                result["after_state"]=digest(np.concatenate([np.asarray(v2["robot_state"]["qpos_target14"]).ravel(),
                         ep.task.robot.left_entity.get_qpos(),ep.task.robot.right_entity.get_qpos(),
                         ep.task.cabinet.actor.get_qpos(),ep.task.object.get_pose().p,ep.task.object.get_pose().q]))
                if name=="native": reference2=rgb2.copy()
                else:
                    result["after_mae"]=np.abs(rgb2.astype(np.int16)-reference2.astype(np.int16)).mean(axis=(1,2,3)).tolist()
        write(root/f"lane-{lane}-{name}.json", result)''')
once('again.astype(np.int16)-reference.astype(np.int16)','again.astype(np.int16)-reference2.astype(np.int16)')
once('target._update_render))','(target._update_render if display is None else lambda:paint(task, display, times))))')
from display141 import paint
once('            result["rgb"] = list(map(digest,rgb))','            np.save(root/f"{lane}-{name}-0.npy",rgb)\n            result["rgb"] = list(map(digest,rgb))')
once('                result["after_rgb"]=', '                np.save(root/f"{lane}-{name}-50.npy",rgb2)\n                result["after_rgb"]=')
exec(compile(src,str(here.with_name('start139.py')),'exec'))
if __name__=="__main__":
    mode=sys.argv[1]
    if mode in ('mock','worker'):worker(Path(sys.argv[2]),int(sys.argv[3]),mode=='mock')
    elif mode in ('dry','run'):suite(Path(sys.argv[2]),mode=='dry')
    else:raise ValueError(mode)
