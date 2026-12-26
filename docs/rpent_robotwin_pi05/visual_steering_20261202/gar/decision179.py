"""Offline only. All checks use measured RGB, calibrated geometry and proposed joint commands."""
from scene178 import check as stationary, observe, fk, ARM, np

def regions(q,left,xy,rails,patch,mass,scheduled):
    """State at index zero, followed by 50 or 100 proposed actions. Distances in metres."""
    known=np.isfinite(rails).all(1)&np.isfinite(q).all((1,2))&np.isfinite(xy).all(1)
    active=known&~np.asarray(scheduled,dtype=bool)
    stable=stationary(q,left,xy,rails,patch,mass,scheduled)
    z=left[:,:,2]
    dist=np.linalg.norm(left[:,:,:2]-xy[:,None],axis=2)
    speed=np.linalg.norm(np.diff(left,axis=1),axis=2)
    closed=np.abs(rails[:,1]-rails[:,4])<.020
    grip=q[:,:,6]
    # The hand starts at home. Check approach near the table, including every step after closure.
    approach=(z[:,0]>.90)&(grip[:,0]>.90)&(q[:,:,13].min(1)>.80)&(grip[:,-8:].max(1)<.2)
    low=z<.80
    close=active&closed&approach&(z.min(1)>.75)&(z[:,-1]<.80)&(speed.max(1)<.020)
    gentle=close&(np.where(low[:,1:],speed,0).max(1)<.010)
    offset=np.where(low,dist,0).max(1)
    # Require a visible grip and a completed ascent away from the cabinet before widening the allowance.
    edge,texture,color=patch.T
    seen=(edge>90)&(edge<180)&((texture>60)|(color>500)|(mass>.60))
    out=np.linalg.norm(left[:,:,:2]-rails[:,None,:2],axis=2).min(1)>.28
    held=active&seen&(grip.max(1)<.20)&(z[:,0]<.80)
    upright=(np.where(z<.87,dist,0).max(1)<.030)&(speed.max(1)<.030)
    rise=held&upright&((np.maximum.accumulate(z,axis=1)-z).max(1)<.020)
    return dict(baseline=stable,loose_pick=gentle&(offset<.015),pick=gentle&(offset<.010),
                loose_lift=rise,lift=rise&closed&out&(z[:,-1]>.875))

def drawer(q,left,rails):
    """Diagnostic only. Approximate the held parcel with horizontal and vertical margins.
    The drawer moves along y. Cabinet x is read at reset. Current drawer y is observed.
    Half width 101 mm, side top 103 mm, front +128 mm relative to task anchor.
    """
    open_jaw=q[:,:,6]>.2
    release=np.argmax(open_jaw,1)
    b=np.arange(len(q))
    valid=(rails[:,1]-rails[:,4]>.110)&~open_jaw[:,0]&open_jaw.any(1)&np.isfinite(rails).all(1)
    x,y,z=(left-rails[:,None,[0,4,5]]).transpose(2,0,1)
    before=np.arange(left.shape[1])<=release[:,None]
    side=(abs(abs(x)-.101)<.035)&(y>-.100)&(y<.175)
    front=(abs(y+.068)<.035)&(abs(x)<.15)
    gap=np.minimum(np.where(side&before,z-.103,np.inf),np.where(front&before,z-.128,np.inf)).min(1)
    radial=np.hypot(x[b,release],y[b,release])
    return valid,gap,radial,z[b,release]

def bypass(q,left,xy,rails,patch,mass,scheduled):
    r=regions(q,left,xy,rails,patch,mass,scheduled)
    return r['baseline']|r['pick']|r['lift']

def direct(reset,head,wrist,cam,finder,state,plan,scheduled):
    if scheduled or plan.shape not in ((50,14),(100,14)) or state.shape!=(14,):return False
    xy,rails,patch,mass=observe(reset,head,wrist,cam,finder)
    q=np.vstack((state,plan))
    left=fk(ARM,q[:,:6])
    return bool(bypass(q[None],left[None],xy[None],rails[None],patch[None],np.array([mass]),[scheduled])[0])
