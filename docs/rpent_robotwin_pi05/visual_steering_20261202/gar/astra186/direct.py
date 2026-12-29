"""Astra/RT2. One declarative action grammar for single decisions and segments.
Simulator and planner are supplied by the caller. Importing this file does no I/O.
"""
import ast
from io import BytesIO
import json
from time import monotonic

import numpy as np

HANDS = ("left", "right")
SCHEMA = {"type": "object", "properties": {"code": {"type": "string"}},
          "required": ["code"], "additionalProperties": False}


def vector(x, n):
    if not isinstance(x, (list, tuple)) or len(x) != n or any(type(v) not in (int,float) for v in x):
        raise ValueError("expected a numeric vector")
    v = np.asarray(x, dtype=float)
    if not np.isfinite(v).all():
        raise ValueError("non-finite target")
    return v


def parse(code, horizon, single=False):
    """Accept only literal move(...) calls. Never execute or compile a program."""
    if not isinstance(code, str) or len(code) > 4096:
        raise ValueError("expected a short string")
    calls = ast.parse(code).body
    if not 1 <= len(calls) <= (1 if single else 12):
        raise ValueError("wrong number of calls")
    out = []
    for stmt in calls:
        c = stmt.value if isinstance(stmt, ast.Expr) else None
        if not (isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "move"
                and len(c.args) == 2 and c.keywords):
            raise ValueError("use move(t, arm, xyz=..., wxyz=..., opening=...)")
        t, arm = map(ast.literal_eval, c.args)
        if type(t) != int or not 1 <= t <= min(160,horizon) or arm not in HANDS:
            raise ValueError("invalid time or arm")
        if out and t < out[-1]["slot"]:
            raise ValueError("sort by arrival step")
        if any(p["slot"] == t and p["arm"] == arm for p in out):
            raise ValueError("combine fields of the same arm and step")
        point = dict(slot=t, arm=arm)
        for k in c.keywords:
            v = ast.literal_eval(k.value)
            if k.arg in point:
                raise ValueError("duplicate field")
            if k.arg == "xyz":
                point["xyz"] = vector(v, 3).tolist()
            elif k.arg == "wxyz":
                q = vector(v, 4)
                if abs(np.linalg.norm(q)-1) > .02:
                    raise ValueError("expected a unit quaternion")
                point["wxyz"] = (q/np.linalg.norm(q)).tolist()
            elif k.arg == "opening" and type(v) in (int,float) and 0 <= v <= 1:
                point["opening"] = v
            else:
                raise ValueError("invalid field or gripper target")
        out.append(point)
    return out


def interpolate(ee, points):
    """World EE, independent position/rotation/opening on each arm. Hold other fields."""
    start = np.asarray(ee,float).reshape(2,8)
    y = np.tile(start[None], (points[-1]["slot"],1,1))
    for j, arm in enumerate(HANDS):
        for key, col in (("xyz",slice(3)),("wxyz",slice(3,7)),("opening",slice(7,8))):
            prev, x = 0, start[j,col]
            for g in points:
                if g["arm"] != arm or key not in g:
                    continue
                end, z = g["slot"], np.atleast_1d(g[key])
                f = np.arange(1,end-prev+1)[:,None]/(end-prev)
                if key == "wxyz":
                    x = x/np.linalg.norm(x)
                    if x @ z < 0:
                        z = -z
                    theta = np.arccos(np.clip(x @ z,0,1))
                    zt = (np.sin((1-f)*theta)*x + np.sin(f*theta)*z)/np.sin(theta) if theta > 1e-6 else (1-f)*x + f*z
                    zt /= np.linalg.norm(zt,axis=1,keepdims=True)
                elif key == "opening":
                    # Closing early can push the object away. Issue the command at its own slot.
                    zt = np.repeat(x[None],end-prev,axis=0)
                    zt[-1] = z
                else:
                    zt = (1-f)*x + f*z
                y[prev:end,j,col] = zt
                y[end:,j,col] = z
                prev,x = end,z
    return y.reshape(-1,16)


def as_goals(points, encode):
    """Use the project's xmodel.encode for the X-specific rotation slot convention."""
    for point in points:
        g = point.copy()
        if "wxyz" in g:
            arm = [0,0,0,*g.pop("wxyz"),1]
            g["rot6d"] = encode(np.asarray([arm+arm]))[0,3:9].tolist()
        yield g


def planner(probe, config, model, timeout_s=150):
    """Inject RPent run_probe_turn or an offline stub. No planner/model selected implicitly."""
    from PIL import Image
    def ask(obs):
        photos = []
        for frame in obs["rgb"]:
            buf = BytesIO()
            Image.fromarray(frame).save(buf,format="PNG")
            photos.append(buf.getvalue())
        prompt = ("Control two arms in RoboTwin. Images in order: head, left wrist, right wrist. "
                  "Return only literal calls, one per line, sorted by arrival step. "
                  "move(t, 'left' or 'right', xyz=[x,y,z], wxyz=[w,x,y,z], opening=0 or 1). "
                  "Omit unchanged fields. Each arm can have one call per step. t is relative to now, "
                  "starting at 1. XYZ and rotation interpolate from their previous target (initially current). "
                  "The gripper switches on its specified step, never before. "
                  "Use world EE in metres. The TCP is 0.12 m along local +x. Quaternions are unit wxyz. "
                  "0 closes and 1 opens. Current state is left and right [xyz,wxyz,opening]. "
                  "New observations arrive after the last target. "
                  + json.dumps({k:v for k,v in obs.items() if k != "rgb"},ensure_ascii=False))
        reply = probe(config,prompt=prompt,model=model,timeout_s=timeout_s,
                      image_bytes=photos,output_schema=SCHEMA)
        return json.loads(reply)["code"]
    return ask


def tcp_xyz(ee):
    pair = np.asarray(ee, dtype=float).reshape(2,8)
    w,x,y,z = pair[:,3:7].T
    axis = np.stack([1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)],axis=1)
    return pair[:,:3] + .12*axis


def play(ep, text, ask, observe, *, single, max_turns, capture=None, record_step=None):
    """One already-reset RT2 episode. capture(obs, event, executed) can persist offline traces."""
    task = ep.task
    t0 = monotonic()
    events = []
    feedback = ""
    stop = "turn_limit"
    for _ in range(max_turns):
        if task.eval_success or ep.step >= ep.limit:
            break
        tic = monotonic()
        images, ee, calib = observe(task)
        limit = min(160,ep.limit-ep.step)
        obs = dict(instruction=text,rgb=images,ee=np.asarray(ee).reshape(2,8).tolist(),
                   tcp_xyz=tcp_xyz(ee).tolist(), cameras=calib,step=ep.step,
                   last=feedback,max_t=limit,max_calls=1 if single else 12)
        ready = monotonic()
        event = dict(start=ep.step,observe_s=ready-tic,points=[])
        executed = []
        stop_now = False
        try:
            code = ask(obs)
        except TimeoutError:
            stop, stop_now = "planner_timeout", True
        asked = monotonic()
        event["planner_s"] = asked-ready
        if not stop_now:
            try:
                points = parse(code,limit,single)
            except (ValueError,TypeError,SyntaxError,OverflowError,RecursionError) as exc:
                feedback = "No movement. Check call format. " + str(exc)[:100]
                event["invalid"] = feedback
            else:
                event["points"] = points
                for u in interpolate(ee,points):
                    task.take_action(u.copy(),action_type="ee")
                    ep.step += 1
                    if ep.step != task.take_action_cnt:
                        raise RuntimeError("control clock mismatch")
                    executed.append(u)
                    if record_step:
                        record_step(task)
                    if task.eval_success or ep.step >= ep.limit:
                        break
                feedback = points
        event.update(end=ep.step,controller_s=monotonic()-asked)
        events.append(event)
        if capture:
            capture(obs, event, np.asarray(executed).reshape(-1,16))
        if stop_now:
            break
    success = bool(task.eval_success)
    stop = "success" if success else "step_limit" if ep.step >= ep.limit else stop
    for _ in range(200):
        task.scene.step()
    return dict(seed=ep.seed,mode="single" if single else "segment",steps=ep.step,
                success=success,stable=bool(task.check_success()),stop=stop,
                turns=len(events),targets=sum(len(e["points"]) for e in events),
                planner_s=sum(e["planner_s"] for e in events),wall_s=monotonic()-t0,events=events)


def observe_rt2(task):
    """Use the 182 renderer and X-VLA's actual two-hand state. Whitelist observation inputs."""
    from record182 import camera_frame, CAM
    from rtcase import state
    views, images = camera_frame(task,task,True)
    calib = [{key:np.asarray(views[cam][key]).tolist() for key in ("intrinsic_cv","extrinsic_cv")}
             for cam in CAM]
    ee,tcp = state(task)
    if not np.allclose(tcp_xyz(ee),tcp[:,:3],atol=1e-5,rtol=0):
        raise ValueError("RT2 TCP and end-effector convention mismatch")
    return images, ee, calib
