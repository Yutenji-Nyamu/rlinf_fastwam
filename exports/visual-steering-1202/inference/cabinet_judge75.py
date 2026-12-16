"""One predicate for saved states, rollout control and teacher handoffs."""
from math import dist
from cabinet_recenter_slots import carrying

def placement(obj,goal,tip,initial,opening,both,remaining,limit=.10):
    if not both or not len(remaining) or opening>.15 or dist(obj,tip)>.10:return
    if not carrying(initial[1][1]-goal[1],obj[2]-initial[0][2]):return
    jaw=remaining[:6,6]
    if float(jaw[0])-opening<=.02:return
    error=max(abs(obj[0]-goal[0]),abs(obj[1]-goal[1]))
    if error>=limit and float(jaw.max())>=.20:return 'align'
    if error<=.025 and .007<obj[2]-goal[2]<.12:return 'release'

def carry_risk(xyz,start,jaws,won):
    """Look only inside a just issued chunk, never at the subsequent camera or action."""
    import numpy as np
    if won:return
    rows=xyz[start:]
    offset=np.abs(rows[:,0,:2]-rows[:,1,:2]).max(1)
    jump=np.linalg.norm(np.diff(rows[:,0,:2],axis=0),axis=1)
    if len(jump)>2 and np.any((jump[2:]>.18)&(jaws[2:]<.2)):
        return ['carry',start+2]
    inside=np.where(offset<=.025)[0]
    moving_out = offset[-1]>.04 and 2*offset[-1]-offset[-2]>.05 and jaws[-1]>.5
    if len(inside) and (moving_out or np.any((offset[inside[0]+1:]>.05)&(jaws[inside[0]:]>.2))):
        return ['release',start+int(inside[0])]
