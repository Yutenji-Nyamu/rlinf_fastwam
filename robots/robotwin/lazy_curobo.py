"""Initialize the original cuRobo planner only when a planning method needs it.

QPOS policy actions and the native NumPy gripper interpolation need no cuRobo
MotionGen. Recovery still gets the exact original planner, with both warmups.
This is process-local and opt-in; the installed robotwin package is untouched.
"""
import os
import threading


def lazy_planner_class(original):
    class LazyCuroboPlanner(original):
        def __init__(self, *args, **kwargs):
            self._rpent_init_args = (args, kwargs)
            self._rpent_init_lock = threading.RLock()
            self._rpent_initialized = False

        def __getattr__(self, name):
            if name.startswith('_rpent_'):
                raise AttributeError(name)
            with self._rpent_init_lock:
                pending = self._rpent_init_args
                if pending is not None:
                    # Guard against recursively handling an invalid attribute
                    # inside the original initializer.
                    self._rpent_init_args = None
                    original.__init__(self, *pending[0], **pending[1])
                    self._rpent_initialized = True
                return object.__getattribute__(self, name)
    return LazyCuroboPlanner


def install_lazy_curobo():
    default = '1' if os.environ.get('RPENT_SHARED_POLICY') == '1' else '0'
    if os.environ.get('RPENT_LAZY_CUROBO', default) != '1':
        return False
    from robotwin.envs.robot import planner, robot
    original = planner.CuroboPlanner
    if original is None:
        raise RuntimeError('The original cuRobo planner is unavailable')
    if getattr(original, '_rpent_lazy_class', False):
        return True
    wrapped = lazy_planner_class(original)
    wrapped._rpent_lazy_class = True
    planner.CuroboPlanner = wrapped
    robot.CuroboPlanner = wrapped
    return True
