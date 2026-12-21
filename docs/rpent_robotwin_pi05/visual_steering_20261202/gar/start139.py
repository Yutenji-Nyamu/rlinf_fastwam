"""Isolated 8-lane drawer reset experiment. The original trainer and evaluator are unchanged."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic as now, sleep
from types import SimpleNamespace
from unittest.mock import patch

from gar_scene135 import write
from size_runtime import AP, B, environment

PAIRS = [(104,172),(8,195),(514,963),(53,658),(61,129),(871,982),(234,929),(831,888)]
PHASES = ("warm", "native", "reuse")


def timed(book, key, fn):
    def call(*a, **kw):
        start = now()
        try:
            return fn(*a, **kw)
        finally:
            book[key] = book.get(key, 0.) + now()-start
    return call


class Camera:
    def __init__(self, native, name, times):
        self.native, self.name, self.times = native, name, times

    def __getattr__(self, attr):
        value = getattr(self.native, attr)
        if attr not in ("take_picture","get_picture","get_picture_cuda"):
            return value
        return timed(self.times, self.name+"."+attr, value)


def borrow(task, display):
    """Move the display's articulated and rigid geometry only. As in sim_bench61."""
    assert (task.selected_modelname, task.selected_model_id) == (
        display.selected_modelname, display.selected_model_id)
    def arms(t):
        return t.robot.left_entity, t.robot.right_entity, t.cabinet.actor
    for src, dst in zip(arms(task), arms(display)):
        dst.set_qpos(src.get_qpos())
    display.cabinet.actor.set_root_pose(task.cabinet.actor.get_root_pose())
    display.object.actor.set_pose(task.object.get_pose())


def wrap_task(factory, record, display):
    def create(*a, **kw):
        task = factory(*a, **kw)
        for key in ("setup_demo", "setup_scene", "load_camera", "load_robot", "load_actors", "check_stable"):
            if hasattr(task, key):
                setattr(task, key, timed(record["construction"], key, getattr(task, key)))
        native = task.get_obs

        def observe(*args, **kwargs):
            start = now()
            times = {}
            target = task if display is None else display
            reset = not record["observations"]
            if reset:
                task._full139 = (list(task.cameras.static_camera_list),
                                 list(task.cameras.static_camera_name), task.cameras.head_camera_id)
            if display is not None:
                timed(times, "transfer", borrow)(task, display)
            cameras = target.cameras
            with ExitStack() as stack:
                def wrap(obj, attr, value):
                    stack.enter_context(patch.object(obj, attr, value))
                if display is not None:
                    wrap(task, "cameras", cameras)
                    # Reset happens before the policy3 profile prunes auxiliary static views.
                    if reset:
                        originals, names, head = display._full139
                        assert list(names) == list(task._full139[1])
                        wrap(cameras,"static_camera_list",originals)
                        wrap(cameras,"static_camera_name",names)
                        wrap(cameras,"head_camera_id",head)
                names = list(cameras.static_camera_name)
                wrap(task, "_update_render", timed(times, "update_render", target._update_render))
                wrap(cameras, "update_picture", timed(times, "update_picture", cameras.update_picture))
                wrap(cameras, "get_rgb", timed(times, "get_rgb", cameras.get_rgb))
                wrap(cameras, "get_depth", timed(times, "get_depth", cameras.get_depth))
                wrap(cameras, "left_camera", Camera(cameras.left_camera, "left", times))
                wrap(cameras, "right_camera", Camera(cameras.right_camera, "right", times))
                wrap(cameras, "static_camera_list", [Camera(c, n, times)
                                                    for c,n in zip(cameras.static_camera_list, names)])
                value = native(*args, **kwargs)
            times["total"] = now()-start
            record["observations"].append(times)
            return value
        task.get_obs = observe
        return task
    return create


def worker(root, lane, dry):
    held = []
    if not dry:
        import numpy as np
        import resource
        from gar_memory135 import live
        from size_solver_cache import enable_if_verified
        from size_eval_episode import Episode, Pi05VLAClient
        from robotwin.envs import vector_env
        scope = json.loads(Path(os.environ["RLINF_OPENDW_GPU_SCOPE_MANIFEST"]).read_bytes())
        card = 5 + lane % 2
        assert str(card) == os.environ["CUDA_VISIBLE_DEVICES"] == str(scope["physical_gpu"])
        assert os.environ["LD_PRELOAD"] == scope["marker_path"]
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft < 8192:
            resource.setrlimit(resource.RLIMIT_NOFILE, (8192 if hard == -1 else min(8192,hard), hard))
        state = B/"size-ranking-1207"
        enable_if_verified(state/"solver-cache-verified.json")
        args = SimpleNamespace(condition="A", checkpoint=str(root/"empty"), policy_endpoint="http://127.0.0.1:1",
                               instruction_manifest=B/"public/cabinet-train-origin192-v1.json",
                               screened_reset=(state/"cabinet-screened-reset-verified.json").is_file())

        def digest(array):
            a = np.asarray(array)
            return hashlib.sha256(str((a.shape, a.dtype)).encode()+a.tobytes()).hexdigest()
    print("ready",flush=True)
    for j, name in enumerate(PHASES):
        assert sys.stdin.readline().strip() == name
        seed = PAIRS[lane][int(j>0)]
        result = dict(seed=seed, construction={}, observations=[])
        if not dry:
            if live(card, "free", 8000) < 8000:
                raise RuntimeError("Insufficient free memory")
            display = held[0].task if name == "reuse" else None
            args.output = root/name
            instrument = wrap_task(vector_env.class_decorator, result, display)
            with patch.object(Pi05VLAClient, "validate_contract", lambda self:None), \
                    patch.object(vector_env,"class_decorator",instrument):
                start = now()
                ep = Episode(args, seed)
                result["setup"] = now()-start
                held.append(ep)
            start = now()
            view, _ = ep.observe()
            result["policy_observe"] = now()-start
            rgb = np.stack([view["views"][key]["rgb"] for key in ("head","left_wrist","right_wrist")])
            result["rgb"] = list(map(digest,rgb))
            result["state"] = digest(np.concatenate([np.asarray(view["robot_state"]["qpos_target14"]).ravel(),
                              np.asarray(json.loads((ep.out/"initial.json").read_bytes())["xyz"]).ravel(),
                              ep.task.robot.left_entity.get_qpos(),ep.task.robot.right_entity.get_qpos(),
                              ep.task.cabinet.actor.get_qpos(),ep.task.cabinet.actor.get_root_pose().p,
                              ep.task.cabinet.actor.get_root_pose().q,ep.task.object.get_pose().q]))
            if name == "native":
                reference = rgb
            if name == "reuse":
                delta = np.abs(rgb.astype(np.int16)-reference.astype(np.int16))
                result["mae"] = delta.mean(axis=(1,2,3)).tolist()
                result["peak"] = delta.max(axis=(1,2,3)).tolist()
                result["fraction"] = (delta>0).mean(axis=(1,2,3)).tolist()
        write(root/f"lane-{lane}-{name}.json", result)
    assert sys.stdin.readline().strip() == "release"
    drain = {}
    if not dry:
        repeat, _ = held[1].observe()
        again = np.stack([repeat["views"][key]["rgb"] for key in ("head","left_wrist","right_wrist")])
        drain["native_repeat_mae"] = np.abs(again.astype(np.int16)-reference.astype(np.int16)).mean(axis=(1,2,3)).tolist()
    for name, ep in reversed(list(zip(PHASES,held))):
        del ep.task._full139
        timed(drain,name,ep.env.offload)(clear_cache=True)
    write(root/f"drain-{lane}.json",drain)


def suite(root, dry):
    from size_experiment_queue import stop_process
    os.sched_setaffinity(0, os.sched_getaffinity(0) - set(range(32,38)))
    start = now()
    phases, workers = [], []
    bank = json.loads((B/"public/cabinet-train-origin192-v1.json").read_bytes())
    for lane, pair in enumerate(PAIRS):
        a,b = map(bank["seeds"].index, pair)
        assert a < b and a//96 == b//96 and a%8 == b%8 == lane
        assert len({bank["by_seed"][str(s)]["episode_info"]["{A}"] for s in pair}) == 1
    with ExitStack() as stack:
        for i in range(8):
            env = dict(os.environ) if dry else environment(5+i%2)
            env["PYTHONPATH"] = str(B/"ops")+os.pathsep+env.get("PYTHONPATH","")
            log = stack.enter_context((root/f"lane-{i}.log").open("w"))
            p = subprocess.Popen([sys.executable if dry else AP, "-Bu", __file__, "mock" if dry else "worker",
                                  str(root), str(i)],stdin=subprocess.PIPE, stdout=log, stderr=log, text=True,
                                 cwd=B/"rpent", env=env)
            workers.append(p)
            stack.callback(stop_process,p)

        def signal_all(message):
            for worker in workers:
                worker.stdin.write(message+"\n")
                worker.stdin.flush()

        for phase in PHASES:
            files = [root/f"lane-{i}-{phase}.json" for i in range(8)]
            t = now()
            signal_all(phase)
            while not all(p.exists() for p in files):
                if any(p.poll() is not None for p in workers):
                    raise RuntimeError("See worker log")
                sleep(.025)
            phases.append(dict(phase=phase, wall_s=now()-t, samples=[json.loads(p.read_bytes()) for p in files]))
            write(root/"progress.json", phases)
        t = now()
        signal_all("release")
        codes = [p.wait() for p in workers]
        write(root/"result.json",dict(simulated=dry, seconds=now()-start, drain_s=now()-t,
                                     codes=codes, phases=phases))
        assert not any(codes)


def controller(mode, identity):
    # Use the verified 138 controller verbatim except for the selected phase, new path and first save.
    previous = Path(__file__).with_name("scene138.py")
    text = previous.read_text()
    for old,new in [
            ('/scene138"', '/start139"'), ('"scene138"', '"start139"'),
            ('"grasp"', '"open"'), ('slot3-grasp-', 'slot3-open-'), ("TARGET = 28000","TARGET = 500"),
            ('TEST = OPS / "gar_scene135.py"', 'TEST = Path(__file__).resolve()'),
            ('return max(int(p.parent.name[12:]) for p in job.glob("checkpoints/global_step_*/size_complete.json"))',
             'return max((int(p.parent.name[12:]) for p in job.glob("checkpoints/global_step_*/size_complete.json")), default=0)'),
            ("    checkpoint(job, TARGET-500)", "    assert 0 < last_update(launch) < TARGET")]:
        assert old in text
        text = text.replace(old,new)
    context = dict(__file__=__file__, __name__="controller139")
    exec(compile(text, str(previous), "exec"), context)
    context["main"](mode, identity)


if __name__ == "__main__":
    mode, arg = sys.argv[1:3]
    if mode in ("check","arm"):
        controller(mode, json.loads(arg))
    elif mode in ("mock","worker"):
        worker(Path(arg),int(sys.argv[3]),mode=="mock")
    elif mode in ("dry","run"):
        suite(Path(arg),mode=="dry")
    else:
        raise SystemExit(2)
