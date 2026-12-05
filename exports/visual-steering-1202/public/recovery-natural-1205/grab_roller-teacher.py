def recover(primitives):
    import numpy as np
    from pathlib import Path

    results = []

    def run(name, fn, **kwargs):
        try:
            data = fn(**kwargs)
            results.append({"action": name, "data": data})
            if isinstance(data, dict) and (data.get("plan_failed") or data.get("runtime_failure") or data.get("runtime_failed") or data.get("success") is False or data.get("error")):
                return False
            return True
        except Exception as exc:
            results.append({"action": name, "error": str(exc)})
            return False

    try:
        geometry = np.load(Path(__file__).resolve().parent / "replay-entry-geometry.npz")
        point = np.asarray(geometry["world_xyz"][99, 165], dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            return {"results": results, "error": "Selected roller pixel has invalid geometry"}
        state = primitives.env.last_info["robot_state"]
        left_eef = np.asarray(state["left_eef_pose"], dtype=float)
        left_tcp = np.asarray(state["left_tcp_pose"], dtype=float)
        if not np.all(np.isfinite(left_eef)) or not np.all(np.isfinite(left_tcp)):
            return {"results": results, "error": "Invalid left arm pose"}
        offset = left_eef[:3] - left_tcp[:3]
        quat = left_eef[3:7].tolist()
        above = point + offset + np.array([0.0, 0.0, 0.08])
        contact = point + offset
        if not run("open left", primitives.set_gripper, arm="left", val=1.0, steps=10):
            return {"results": results}
        if not run("approach left end", primitives.move_to, arm="left", xyz=above.tolist(), quat=quat, gripper=1.0, substeps=0):
            return {"results": results}
        if not run("contact left end", primitives.move_to, arm="left", xyz=contact.tolist(), quat=quat, gripper=1.0, substeps=0):
            return {"results": results}
        if not run("close left", primitives.set_gripper, arm="left", val=0.0, steps=10):
            return {"results": results}
        # Raise each closed hand in small alternating increments to limit tilt.
        for _ in range(3):
            for arm in ("left", "right"):
                state = primitives.env.last_info["robot_state"]
                pose = np.asarray(state[arm + "_eef_pose"], dtype=float)
                if pose.shape != (7,) or not np.all(np.isfinite(pose)):
                    return {"results": results, "error": "Invalid current pose for " + arm}
                target = pose[:3] + np.array([0.0, 0.0, 0.025])
                if not run("lift " + arm, primitives.move_to, arm=arm, xyz=target.tolist(), quat=pose[3:7].tolist(), gripper=0.0, substeps=0):
                    return {"results": results}
        return {"results": results, "eval_success": primitives.status()["eval_success"]}
    except Exception as exc:
        return {"results": results, "error": str(exc)}
