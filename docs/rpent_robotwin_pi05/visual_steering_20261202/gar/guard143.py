"""A veto before the first live command. The simulator fork is discarded after a synthetic close."""
import numpy as np


def reaxis(engine, empty, last, current):
    from width141_guard import closing_probe
    from pose141 import privileged
    from eval142_planner import clock
    from route140 import pack,ROLES
    check=closing_probe(engine.ep.task,empty,engine.contact,last)
    if not check['warn']:
        return
    # The last 15 actions were synthetic. Never reuse this fork for future observations.
    engine.used=None
    current['width_check']=check
    if not check['change_axis']:
        return
    # The alternative is planned from the unmodified reset. No action has been issued.
    ep,arm=engine.restore([])
    alt=privileged(ep.task,arm)
    if alt is None:
        check['no_solution']=True
        return
    pose,_,_=alt
    q0=np.asarray(ep.env._robot_state(ep.sub)['qpos_target14'],float)
    _,delta=clock().current(q0[None],np.asarray(engine.history[:1]))
    slots=dict(zip(ROLES,delta))
    points=pack('pick',2,[(slots[key],key,pose[key]) for key in ('approach','pick')])['goals']
    if len(points)!=2 or not 0<slots['approach']<slots['pick']<=50:
        check['bad_slots']=True
        return
    current.update(reason='confirmed_width',route='reaxis',first=0,cut=0)
    return dict(decision=current,goals=points,xyz=engine.history[0][:6].tolist())
