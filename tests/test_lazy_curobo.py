from robots.robotwin.lazy_curobo import lazy_planner_class


def test_qpos_gripper_does_not_initialize_but_planning_initializes_once():
    calls = []
    class Planner:
        def __init__(self, robot):
            calls.append(robot)
            self.motion_gen = object()
        def plan_grippers(self, start, end):
            return (start, end)
        def plan_path(self):
            return self.motion_gen
    wrapped = lazy_planner_class(Planner)
    planner = wrapped('left')
    assert isinstance(planner, Planner)
    assert planner.plan_grippers(1, 0) == (1, 0)
    assert calls == []
    first = planner.plan_path()
    assert first is planner.plan_path()
    assert calls == ['left'] and planner._rpent_initialized
