"""Astra xyz edits are specified at the finger pad. An explicit rotation is always binding."""
import numpy as np

def grouped(side,draft,edits,free_wrist=False):
    from pack187 import ARMS,TOOL,pose
    from free187 import convert
    groups={};kept=[];rejected=[];relaxed=[]
    for e in edits:groups.setdefault((e['slot'],e['arm']),[]).append(e)
    for (slot,arm),items in groups.items():
        try:kept.extend(convert(side,draft,items));continue
        except (AssertionError,ValueError) as ex:
            message=str(ex)
        # Only for an explicitly positional constraint. Never relax an explicit rotation
        # or the 3mm positional envelope. Keep the jaw command atomic with this target.
        if free_wrist and side=='pi' and ' unreachable.' in message and {e['target'] for e in items} <= {'xyz','opening'}:
            rest=[e for e in items if e['target']!='xyz']
            i=('left','right').index(arm)
            old=draft[slot-1].reshape(2,-1)[i]
            r=pose(i,old)[1]
            p=np.array(next(e['values']for e in items if e['target']=='xyz'))
            for wt in [.035,.015,.006,.002,.0005,0.]:
                q,ep,er=ARMS[i].ik(p,r,old[:6],pad=TOOL,wt=wt,max_iter=64)
                if not np.isfinite([*q,ep,er]).all()or ep>.003:continue
                if not np.all((q>=ARMS[i].lo)&(q<=ARMS[i].hi)):continue
                kept.extend(convert(side,draft,rest))
                kept.append(dict(slot=slot,offset=i*7,values=q.tolist(),role='review_astra'))
                relaxed.append(dict(slot=slot,arm=arm,mm=round(float(ep*1000),3),deg=round(float(np.degrees(er)),3)))
                break
            else:rejected.append([slot,arm,message[:110]])
        else:rejected.append([slot,arm,message[:110]])
    return kept,rejected,relaxed
