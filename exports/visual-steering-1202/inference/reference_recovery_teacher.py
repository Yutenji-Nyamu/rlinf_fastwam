"""Root Codex candidate using the visible drop and successful recorded poses.

Sources: actual reference step 63 grasp / 142 release; Agentic-Teacher's
successful-reference repair; original RoboTwin expert's 0.1m grasp/lift offset.
"""
from pathlib import Path
import numpy as np


def recover(primitives):
    root = Path(__file__).parent
    reference = root.parent / 'behavior-1203-01/native_steps/policy'
    with np.load(root/'replay-entry-geometry.npz', allow_pickle=False) as snapshot:
        xyz = snapshot['world_xyz'][104, 160].copy()
    with np.load(reference/'step-000063.npz', allow_pickle=False) as sample:
        grasp_z = float(sample['left_tcp_pose'][2])
    with np.load(reference/'step-000142.npz', allow_pickle=False) as sample:
        release_eef = sample['left_eef_pose'].copy()
    state = primitives.env.last_info['robot_state']
    current_eef = np.asarray(state['left_eef_pose'])
    offset = current_eef[:3] - np.asarray(state['left_tcp_pose'])[:3]
    quat = current_eef[3:].tolist()
    xyz[2] = grasp_z
    if not np.isfinite(xyz).all():
        raise ValueError('Visible soap pixel has invalid geometry')
    records = []

    def check(result):
        data = result.data
        records.append(data)
        if data.get('success') is False or data.get('stop_reason') == 'plan_failed':
            raise RuntimeError(str(data))
        return data

    def move(tcp, grip):
        check(primitives.move_to(arm='left', xyz=(np.asarray(tcp)+offset).tolist(),
                                 quat=quat, gripper=grip, substeps=0))

    # Use the image-derived object XY, reference grasp height and original
    # pre-grasp/lift distance; retain the current near-vertical orientation.
    above = xyz + np.array([0., 0., .10])
    move(above, 1.)
    move(xyz, 1.)
    check(primitives.set_gripper(arm='left', val=0., steps=10))
    move(above, 0.)
    check(primitives.move_to(arm='left', xyz=release_eef[:3].tolist(),
                             quat=release_eef[3:].tolist(), gripper=0., substeps=0))
    check(primitives.release(arm='left', steps=10))
    return {'native_status': primitives.status(), 'tool_results': records}
