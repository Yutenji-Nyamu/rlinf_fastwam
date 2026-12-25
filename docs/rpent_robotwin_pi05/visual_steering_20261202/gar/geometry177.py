"""Offline rules. Input is limited to observed grippers, command FK and current optical cues."""
import numpy as np

def gates(q,left,obs,wrist):
    # Index 0 is the observation. Every later element is from the *original* plan.
    opened=obs[:,1]-obs[:,4]
    edge,sharp,color=wrist.T
    still=(np.ptp(left,axis=1).max(1)<.02)
    shut=q[:,:,6].max(1)<.20
    outside=left[:,:,0].max(1)<-.12
    closed_scene=abs(opened)<.02
    # Do not extrapolate finger visibility outside the patch measured by wrist177.
    seen=(edge>90)&(edge<200)&((sharp>60)|(color>500))
    vertical=left[:,-1,2]-left[:,-10,2]
    sway=np.ptp(left[:,:,:2],axis=1).max(1)
    stride=np.linalg.norm(np.diff(left,axis=1),axis=-1)
    # No new closure, no descent into the contact band, drawer has not moved.
    free=closed_scene&(q[:,:,[6,13]].min((1,2))>.75)&(left[:,:,2].min(1)>.795)&outside
    # Waiting over the original table area, while the right arm approaches the handle.
    parked=closed_scene&outside&shut&still
    # During a partial pull, keep only nearly vertical, moderate-speed straight lifts.
    lift=outside&shut&(q[:,:,13].max(1)<.20)&(opened>.02)&(opened<.11)
    smooth=(sway<.04)&(vertical>=0)&(stride.max(1)<.025)
    return dict(free=free,parked=parked,visible=seen,lift=lift,smooth=smooth)

def choose(q,left,obs,wrist):
    """Two phases only. Direction changes and weak optical evidence require the existing checker."""
    r=gates(q,left,obs,wrist)
    seen=r['visible']&(wrist[:,0]<180)
    wait=r['parked']&seen
    lift=r['lift']&r['smooth']&seen
    return wait,lift
def route(head0,head,cam,wrist_left,state,plan):
    """Single proposal, including any length up to 100. Send all uncertain measurements for review."""
    from observations177 import fk,ARM,rail
    from wrist177 import finger_edge,patch_score
    q=np.vstack((state,plan))
    if q.shape[1]!=14 or not 11<=len(q)<=101 or not np.isfinite(q).all():return 'preview'
    edge=np.array([[finger_edge(wrist_left),*patch_score(wrist_left)]])
    wait,lift=choose(q[None],fk(ARM,q[:,:6])[None],np.r_[rail(head0,cam),rail(head,cam)][None],edge)
    if wait[0]:return 'hold'
    if lift[0]:return 'lift'
    return 'preview'
