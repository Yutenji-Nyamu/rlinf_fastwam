"""Check for a jammed first grasp on an independent CPU fork before executing it."""
import numpy as np
def too_wide(empty,measured,bits):
    """Early warning on a CPU preview. Require contact and a 2 mm excess on both sliders.
    Inputs are in metres. Apply only to the terminal frame of the first proposal.
    """
    return bool(bits==3 and np.all(np.asarray(measured)>np.asarray(empty)+.002))


from vision110 import finger_joints


def first_grasp(sim,factory,proposal):
    """First 50 proposed actions only, then a synthetic close on the same fork.

    Return a request for a different grasp axis. Never use this fork as the
    live scene, or append the synthetic actions to the executed tape.
    """
    if np.shape(proposal)!=(50,14):
        raise ValueError("expected one 50-step bimanual proposal")
    ep=factory()
    task=ep.task
    probe=sim['touched'](task,[task.object,task.cabinet])
    empty=finger_joints(task.robot)
    for cmd in proposal:
        task.take_action(np.asarray(cmd,dtype=float).copy(),action_type='qpos')
    return closing_probe(task,empty,probe,proposal[-1])


def closing_probe(task,empty,probe,last):
    """Reuse the CPU fork at t=50. Consumes this fork if and only if alarmed."""
    jaw=finger_joints(task.robot)
    warn=too_wide(empty,jaw,int(probe()[0,0]))
    if not warn:
        return dict(warn=False,change_axis=False)
    # Same 15-action close as the narrow-axis alternative in route141_width.
    cmd=np.array(last,dtype=float,copy=True)
    start=float(cmd[6])
    for i in range(1,16):
        cmd[6]=start*(1-i/15)
        task.take_action(cmd.copy(),action_type='qpos')
    closed=finger_joints(task.robot)
    bits=int(probe()[0,0])
    return dict(warn=True,change_axis=(too_wide(empty,closed,bits)),
                contact=bits,closed_mm=(closed*1000).round(3).tolist())
