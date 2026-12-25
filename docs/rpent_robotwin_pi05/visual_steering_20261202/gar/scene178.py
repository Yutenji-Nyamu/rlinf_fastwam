"""Offline pure functions for a calibrated cabinet setup. No simulator state or label input."""
from observations177 import np,rail,ARM,fk
from wrist177 import finger_edge,patch_score
from wrists178 import area

def observe(reset,head,wrist,cam,finder):
    # Fixed anchor, not the instantaneous object position after a push or a grasp.
    try:
        xy=finder.locate(reset,cam)
    except ValueError:
        xy=np.full(2,np.nan)
    return (xy,np.r_[rail(reset,cam),rail(head,cam)],
            np.array([finger_edge(wrist),*patch_score(wrist)]),area(wrist))

def check(q,left,xy,rail_pair,patch,occupancy,scheduled):
    """Row 0 = current, later rows = proposed commands. SI units. True means bypass."""
    opened=rail_pair[:,1]-rail_pair[:,4]
    edge,texture,color=patch.T
    fingers=(edge>90)&(edge<180)
    visible=fingers&((texture>60)|(color>500)|(occupancy>.60))
    # Stay over the observed pickup site, from contact height, without releasing.
    within=np.linalg.norm(left[:,:,:2]-xy[:,None],axis=2).max(1)<.03
    z=left[:,:,2]
    near=within&(z[:,0]<.80)&(q[:,:,6].max(1)<.2)&(opened>-.02)&(opened<.11)
    hold=(np.ptp(left,axis=1).max(1)<.02)&(abs(opened)<.02)
    stride=np.linalg.norm(np.diff(left,axis=1),axis=2).max(1)
    drop=(np.maximum.accumulate(z,axis=1)-z).max(1)
    steady=(drop<.01)&(stride<.025)
    valid=np.isfinite(rail_pair[:,:6]).all(1)&np.isfinite(q).all((1,2))
    return valid&~np.asarray(scheduled,dtype=bool)&near&visible&(hold|steady)

def route(reset,head,wrist,cam,finder,state,plan,scheduled):
    """Use 'preview' for the original slow path, including any already scheduled checks."""
    if scheduled or plan.shape!=(50,14) or state.shape!=(14,):return 'preview'
    if not (np.isfinite(plan).all() and np.isfinite(state).all()):return 'preview'
    xy,rail_pair,patch,mass=observe(reset,head,wrist,cam,finder)
    q=np.vstack((state,plan))
    left=fk(ARM,q[:,:6])
    skip=check(q[None],left[None],xy[None],rail_pair[None],patch[None],np.array([mass]),[scheduled])
    return 'direct' if skip[0] else 'preview'
