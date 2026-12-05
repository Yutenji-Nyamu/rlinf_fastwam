from pathlib import Path
import numpy as np


def recover(primitives):
    results = []
    geometry = {}

    class Halt(Exception):
        pass

    def report(reason):
        return {"stop_reason": reason,
                "eval_success": bool(primitives.status()["eval_success"]),
                "geometry": geometry, "results": results}

    def pose(key):
        p = np.asarray(primitives.env.last_info["robot_state"][key], dtype=float)
        if p.shape != (7,) or not np.isfinite(p).all():
            raise Halt("invalid_robot_pose")
        n = np.linalg.norm(p[3:])
        if n < 1e-8:
            raise Halt("invalid_orientation")
        p = p.copy()
        p[3:] /= n
        return p

    def rotation(q):
        q = np.asarray(q, dtype=float)
        q = q / np.linalg.norm(q)
        w, x, y, z = q
        return np.array([
            [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

    def multiply(a, b):
        w, x, y, z = a
        v, i, j, k = b
        return np.array([w*v-x*i-y*j-z*k,
                         w*i+x*v+y*k-z*j,
                         w*j-x*k+y*v+z*i,
                         w*k+x*j-y*i+z*v])

    def checked(label, method, **kwargs):
        data = method(**kwargs).data
        if not isinstance(data, dict):
            raise Halt("invalid_tool_result")
        keys = ("completed", "stop_reason", "plan_status", "executed_steps",
                "final_dist_m", "gripper_val")
        results.append({"action": label,
                        **{k: data[k] for k in keys if k in data}})
        reason = data.get("stop_reason")
        if data.get("plan_status") not in (None, "Success"):
            raise Halt("plan_failed")
        if reason in ("plan_failed", "runtime_failure", "runtime_error", "budget_exhausted"):
            raise Halt(reason)
        if data.get("success") is False or data.get("error"):
            raise Halt(reason or "runtime_failure")
        if primitives.status()["eval_success"]:
            raise Halt("native_success")
        if data.get("completed") is False:
            raise Halt(reason or "incomplete_execution")
        distance = float(data.get("final_dist_m", 0.0))
        if not np.isfinite(distance) or distance > 0.020:
            raise Halt("target_not_reached")

    try:
        if primitives.status()["eval_success"]:
            return report("native_success")

        path = Path(__file__).resolve().with_name("replay-entry-geometry.npz")
        with np.load(path, allow_pickle=False) as saved:
            world = np.asarray(saved["world_xyz"], dtype=float)
            rgb = np.asarray(saved["head"])
            saved_eef = np.asarray(saved["left_eef_pose"], dtype=float)
            saved_tcp = np.asarray(saved["left_tcp_pose"], dtype=float)
        if world.shape != (240, 320, 3) or rgb.shape != (240, 320, 3):
            raise Halt("invalid_geometry_shape")
        for key, stored in (("left_eef_pose", saved_eef),
                            ("left_tcp_pose", saved_tcp)):
            if stored.shape != (7,) or not np.isfinite(stored).all():
                raise Halt("invalid_saved_pose")
            current = pose(key)
            n = np.linalg.norm(stored[3:])
            if n < 1e-8:
                raise Halt("invalid_saved_orientation")
            if np.linalg.norm(current[:3] - stored[:3]) > 0.015:
                raise Halt("stale_geometry")
            if abs(np.dot(current[3:], stored[3:] / n)) < 0.9999:
                raise Halt("stale_orientation")

        # Original image pixels: [row, column].
        grip_points = world[[69, 70, 71], [90, 90, 90]]
        head_points = world[[83, 83, 83], [88, 89, 90]]
        block_points = world[[65, 66, 66], [108, 108, 109]]
        table_points = world[[102, 105, 108], [130, 136, 140]]
        if not np.isfinite(np.concatenate((grip_points, head_points,
                                           block_points, table_points))).all():
            raise Halt("nonfinite_pixel_geometry")
        block_rgb = rgb[[65, 66, 66], [108, 108, 109]].astype(float)
        if not np.all((block_rgb[:, 0] > 140) &
                      (block_rgb[:, 1] < 70) & (block_rgb[:, 2] < 70)):
            raise Halt("block_pixels_not_red")
        grip = np.median(grip_points, axis=0)
        head = np.median(head_points, axis=0)
        block = np.median(block_points, axis=0)
        table_z = float(np.median(table_points[:, 2]))
        if np.linalg.norm(grip - saved_tcp[:3]) > 0.050:
            raise Halt("grip_not_near_left_tcp")
        if np.linalg.norm(head - saved_tcp[:3]) > 0.080:
            raise Halt("inconsistent_head_geometry")
        if not 0.030 < block[2] - table_z < 0.070:
            raise Halt("inconsistent_block_geometry")
        if not 0.030 < head[2] - table_z < 0.120:
            raise Halt("inconsistent_head_clearance")

        q0 = saved_eef[3:] / np.linalg.norm(saved_eef[3:])
        r0 = rotation(q0)
        head_local = r0.T @ (head - saved_tcp[:3])
        offset_local = r0.T @ (saved_eef[:3] - saved_tcp[:3])
        geometry.update(grip_xyz=grip.tolist(), head_xyz=head.tolist(),
                        block_top_xyz=block.tolist(), wrist_tilt_deg=30)

        def estimated_head():
            tcp = pose("left_tcp_pose")
            return tcp[:3] + rotation(tcp[3:]) @ head_local

        def move_head(label, target, quat):
            target = np.asarray(target, dtype=float)
            r = rotation(quat)
            tcp_target = target - r @ head_local
            eef_target = tcp_target + r @ offset_local
            if not np.isfinite(eef_target).all():
                raise Halt("nonfinite_target")
            checked(label, primitives.move_to, arm="left",
                    xyz=eef_target.tolist(), quat=quat.tolist(),
                    gripper=0.0, substeps=0)

        checked("tighten_left_handle_grasp", primitives.set_gripper,
                arm="left", val=0.0, steps=10)
        if float(primitives.env.last_info["robot_state"]["left_gripper"]) > 0.08:
            raise Halt("gripper_not_closed")

        # Pivot around the measured head, drawing the high wrist forward/down.
        pivot = estimated_head()
        for degrees in (12, 30):
            angle = np.deg2rad(degrees) / 2.0
            delta = np.array([np.cos(angle), np.sin(angle), 0.0, 0.0])
            quat = multiply(delta, q0)
            quat /= np.linalg.norm(quat)
            move_head("tilt_retained_hammer_%d" % degrees, pivot, quat)

        raised = estimated_head() + np.array([0.0, 0.0, 0.018])
        move_head("lift_retained_hammer", raised, quat)
        start = estimated_head()
        for index, fraction in enumerate((0.5, 1.0), start=1):
            target = start.copy()
            target[:2] += fraction * (block[:2] - start[:2])
            move_head("align_head_over_block_%d" % index, target, quat)

        for index, gap in enumerate((0.018, 0.008, -0.004), start=1):
            target = block + np.array([0.0, 0.0, gap])
            move_head("lower_head_to_block_%d" % index, target, quat)
        return report("contact_attempt_completed")
    except Halt as error:
        return report(str(error))
    except Exception as error:
        results.append({"error": type(error).__name__, "detail": str(error)})
        return report("runtime_failure")
