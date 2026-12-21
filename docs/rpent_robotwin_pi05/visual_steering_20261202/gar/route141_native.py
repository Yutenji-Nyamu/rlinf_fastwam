"""On-demand CPU adapter for one GAR call. Existing model evaluation remains unchanged."""
import numpy as np
from cabinet_slots import handle_position
from planner119 import Arm
from route141 import online
from route141_replay import recover

def block(clock,env_factory,sim,commands,q,w,proposed,cal):
    """env_factory() resets an independent CPU copy of this scene.
    commands: the actually issued 14-D command tape, including any earlier corrections.
    q and w include the reset. q is the target history used by Clock, w is sensor history.
    proposed contains one fresh model proposal only. No archived future is required.
    """
    t=len(commands)
    if len(q)!=t+1 or len(w)!=t+1:raise ValueError('missing reset or command')
    def start():
        ep=env_factory()
        arm=Arm(ep.task.robot,'left')
        for action in commands:
            ep.task.take_action(np.array(action,float,copy=True),action_type='qpos')
        if not np.allclose(sim['points'](ep.task).ravel(),w[-1,:6],rtol=0,atol=1e-5):
            raise ValueError('CPU fork differs from the current live state')
        return ep,arm

    def preview(actions):
        ep,_=start()
        task=ep.task
        probe=sim['touched'](task,[task.object,task.cabinet])
        tape=[]
        for action in actions:
            task.take_action(action.astype(float,copy=True),action_type='qpos')
            s=ep.env._robot_state(ep.sub)
            contact=probe()
            tape.append(np.r_[sim['points'](task).ravel(),s['left_tcp_pose'][:3],s['right_tcp_pose'][:3],
                              s['left_gripper'],s['right_gripper'],handle_position(task),
                              contact[0,0],contact[1,1]])
            if task.eval_success:break  # terminal physics only, no score returned to screen()
        return np.asarray(tape)

    def simulate(ticket,axis,tilt):
        ep,arm=start()
        for action in proposed[:ticket['cut']-t]:
            ep.task.take_action(action.astype(float,copy=True),action_type='qpos')
        try:
            r=recover(ep,sim,arm,w[0,:6].reshape(2,3),ticket,cal,proposed,axis,tilt)
        except ValueError as err:
            return dict(stop=str(err)[:70])
        return {name:r[name] for name in ('stop','jam','opened','contact') if name in r}
    return online(clock,q,w,proposed,preview,simulate)
