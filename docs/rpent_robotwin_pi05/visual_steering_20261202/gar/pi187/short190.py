"""Keep explicit pose tolerances. A short action need not spend a full 160-step block."""
import numpy as np
def reserve(step,limit,used,version=1):
    if not (0<=step<limit and 0<=used<10 and 1<=version<=3 and used>=version-1):
        raise ValueError("invalid review state")
    # Keep the previous policy whenever affordable. Spend the last review on a
    # real decision, even if subsequent chunks will be autonomous.
    before=10-used+version-1
    future=min((limit-step-1)//160,before-1)
    here=min(3,before-future)
    if version>here:raise ValueError('exhausted')
    return dict(block_max=3,episode_max=10,block_call=version,episode_call=used+1,
                remaining_here=here-version,remaining_total=9-used,reserved_future=future)
def notice(left,remaining):
    if left<=160*remaining+1:return ''
    return '允许按需执行短动作。短动作会增加后续段数。用完审阅次数后由 GAR 自主完成余下步骤。'
def repaired(side,draft,edits,free):
    from flex187 import grouped
    pts,bad,adj=grouped(side,draft,edits,free)
    if not bad:return pts,bad,adj
    from pack187 import ARMS,pose
    from tools183 import link
    from scipy.spatial.transform import Rotation as Rot
    from scipy.optimize import least_squares
    from free187 import convert
    # Rescue narrowly missed poses from the actual arm configuration. All fields
    # in a direct command must remain jointly valid before any are executed.
    for slot,arm,msg in list(bad):
        if 'unreachable.' not in msg:continue
        i=('left','right').index(arm)
        q0=draft[slot-1,7*i:7*i+6]
        items=[a for a in edits if (a['slot'],a['arm'])==(slot,arm)]
        row={v['target']:np.asarray(v['values'],float)for v in items}
        if 'xyz'not in row:continue
        R0=pose(i,np.r_[q0,0.])[1]
        R=link(*row['rotation']) if 'rotation'in row else R0
        def err(q):
            p,r,_=pose(i,np.r_[q,0.])
            return (p-row['xyz'])/.003,Rot.from_matrix(R.T@r).as_rotvec()/.03
        def cost(q):
            a,b=err(q)
            return np.r_[np.linalg.norm(a)*a,np.linalg.norm(b)*b if 'rotation'in row else .0001*b,.001*(q-q0)]
        lo,hi=ARMS[i].lo,ARMS[i].hi
        z=least_squares(cost,np.clip(q0,lo,hi),bounds=(lo,hi),max_nfev=65)
        q=z.x
        mm,rad=map(np.linalg.norm,err(q))
        if not np.isfinite([*q,mm,rad]).all() or mm>1 or ('rotation'in row and rad>1):continue
        pts.extend(convert(side,draft,[v for v in items if v['target']=='opening']))
        pts.append(dict(slot=slot,offset=i*7,values=q.tolist(),role='review_astra'))
        bad.remove([slot,arm,msg])
        adj.append(dict(slot=slot,arm=arm,mm=round(float(mm*3),3),deg=round(float(np.degrees(rad*.03)),3),refined=True))
    return pts,bad,adj
