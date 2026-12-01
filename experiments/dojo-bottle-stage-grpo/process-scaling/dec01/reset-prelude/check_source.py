"""Check the static-draw-only change against two copies of the installed official warmup."""
import ast
from pathlib import Path
from types import SimpleNamespace

from prelude_native import timed_setup_source


def check(module):
    function, = [f for f in ast.walk(ast.parse(module)) if isinstance(f, ast.FunctionDef) and f.name=="setup_scene"]
    source = ast.unparse(function)
    # ast.unparse uses four spaces, matching the generated production module.
    result = {}
    for frames in (10,3):
        calls=[]
        env = SimpleNamespace(
            scene_manager=SimpleNamespace(
                apply_saved_poses=lambda **kw:calls.append("place"),
                layout_manager=SimpleNamespace(check_layout_stability=lambda env:(True,[]))),
            obs_manager=SimpleNamespace(render_for_capture=lambda:calls.append("camera"),
                                        get_obs=lambda:calls.append("observation")),
            _align_layout_success=lambda:calls.append("align"), render=lambda:calls.append("static"),
            sim_step=lambda:calls.append("physics"), num_envs=16, episode_nums=16, unstable_nums=0,
            physx_monitor_enabled=False)
        scope=dict(_clock=lambda:0, _times=[], _static_frames=frames)
        exec(timed_setup_source(source),scope)
        scope["setup_scene"](env,20)
        result[frames]=calls
        assert (calls.count("static"),calls.count("physics"),calls.count("camera"),calls.count("observation"))==(frames,200,10,10)
    assert [s for s in result[10] if s!="static"]==[s for s in result[3] if s!="static"]


if __name__=="__main__":
    import sys
    check(Path(sys.argv[1]).read_text())
    print("10 vs 3 static renders; remaining 200 physics calls and 10 camera deliveries in identical order")
