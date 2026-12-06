"""Test the official hanging motion from an actual failed-policy state with a held mug."""


def recover(primitives):
    readings = [primitives.measure_placement()]
    poses = primitives.mug_hang_poses()
    for stage in ('approach', 'seat'):
        pose = poses[stage]
        motion = primitives.move_to(arm='right', xyz=pose[:3], quat=pose[3:], gripper=0.0, substeps=0)
        readings.append(primitives.measure_placement())
        if primitives.status()['eval_success']:
            return dict(stage=stage, readings=readings)
        if motion.data.get('stop_reason') in ('plan_failed','runtime_failure','budget_exhausted'):
            return dict(stopped=stage, reason=motion.data.get('stop_reason'), readings=readings)
    primitives.release(arm='right', steps=10)
    readings.append(primitives.measure_placement())
    return dict(stage='release', native_success=primitives.status()['eval_success'], readings=readings)
