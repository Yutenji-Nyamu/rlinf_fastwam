"""Optional geometry readout for the two robot agents. No requested motion or progress state."""
import json,numpy as np
from command183 import pear_values
from tools183 import link,pear_state

def sites(geom):
    """Every site is returned on every observation, independently of task progress."""
    o,h,f=(np.array(geom[k],float) for k in ['object','handle','drawer'])
    pull=np.array([0,-.16,0])
    return {
        'bar at full stroke':(1,h+pull),
        'bar at reset':(1,h),
        'bar front clearance':(1,h-[0,.06,0]),
        'cube at reset':(0,o+[0,0,.009]),
        'cube overhead':(0,o+[0,0,.109]),
        'cube transfer clearance':(0,o+[0,0,.159]),
        'open tray above rim':(0,f+pull+[0,0,.136]),
        'open tray center drop':(0,f+pull+[0,0,.110])}

def deltas(poses,geom):
    state=pear_values(poses)
    opts={}
    for name,(i,p) in sites(geom).items():
        rot=link(0,0,-90)if i else link(90,0,0)
        target=pear_state(p,rot,1)[:6].copy()
        if i:
            # At pitch=pi/2 only roll-yaw is observable. Represent the same
            # rotation with the measured yaw to minimize gratuitous wrist turns.
            target[3]+=state[i,5]-target[5]
            target[5]=state[i,5]
        d=target-state[i,:6]
        d[3:]=(d[3:]+np.pi)%(2*np.pi)-np.pi
        opts[name]=[round(float(x),1 if j<3 else 2)for j,x in enumerate(d)]
    return opts
def detail(kind,poses,geom):
    if kind=='pear':
        return ('\nMeasurement tool. Each entry is a relative delta from NOW, '
                '[x,y,z,roll,pitch,yaw]. Right hand for bar, left for all other landmarks. '
                'Only shows geometric distances to the initial or fully open fixture, no order. '
                'Moving to a contact does not change gripper width. To grip send width -9 alone, '
                'to release +9. Keep the width change 0 on all arm motions. '
                'A narrow measured opening after closing can mean a successful grasp. '
                'Apply the selected delta only once. Only bar at reset and cube at reset are actual contacts. '
                'Front clearance and overhead mean there is still air between the target and fingers.\n'+json.dumps(deltas(poses,geom),separators=(',',':')))
    return ('\nMeasured contact map in absolute metres. Fixed xyz at reset and at full stroke. '
        'Right arm for bar contacts, left arm for other contacts. '
        'Use separate gripper calls and absolute destinations. '
        'The bar front clearance is AIR six centimetres from contact, and cube overhead is AIR ten centimetres from contact. '
        'Only bar at reset and cube at reset are actual contacts. Enter from clearance before closing. '
        'A closed right gripper holds the drawer in place until the end.\n'
        +json.dumps({k:p.round(3).tolist()for k,(_,p)in sites(geom).items()},separators=(',',':')))
