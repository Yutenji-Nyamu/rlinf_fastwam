"""No task/actor access at inference. All linear inputs in metres."""
import numpy as np
if __package__:
    from .vision107 import DrawerRGB
else:
    from vision107 import DrawerRGB


class PullFeedback:
    """One decision per pulling attempt. Reset after a retry."""
    def __init__(self, first_rgb, camera, calibration):
        self.tracker = DrawerRGB(first_rgb, camera, calibration)
        self.handle_y = self.tracker.initial[1] + calibration["handle_from_target"][1]
        self.decided = False

    def check(self, rgb, right_xyz, aperture):
        retreat = self.handle_y - right_xyz[1]
        if self.decided or aperture >= .5 or retreat < .145:
            return None
        travel = self.tracker.observe(rgb)["travel"]
        self.decided = True
        # Match the existing drawer's separate closed and open thresholds.
        return dict(retry=bool(travel < .075), travel=float(travel),
                    retreat=float(retreat), open=bool(travel >= .125))


def finger_joints(robot):
    """Actual two left slider coordinates. Do not read the gripper command."""
    entity = robot.left_entity
    joints = list(entity.get_active_joints())
    indices = [joints.index(pair[0]) for pair in robot.left_gripper]
    return entity.get_qpos()[indices].astype(float)


def release_risk(empty_joints, closing_joints):
    """Call after closure. Compare slider mean with that at reset, before approach."""
    return bool(np.mean(closing_joints) > np.mean(empty_joints))
