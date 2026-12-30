"""V2 maps finger-pad edits into checkpoint-specific constraints. Slots are 1..160."""
STYLE={'normal':5,'fast':6,'careful':7,'lift_high':8}
def convert(side,draft,edits):
    from pack187 import ARMS,TOOL,pose
    import numpy as np
    from tools183 import link
    from arm183 import quat
    from scipy.spatial.transform import Rotation
    points={}
    for e in edits:
        s=e['slot'];arm=e['arm'];i=('left','right').index(arm)
        if type(s)!=int or not 1<=s<=160:raise ValueError('slot range')
        typ=e['target']
        if typ not in ('opening','xyz','rotation'):raise ValueError('unknown target')
        row=points.setdefault((s,i),{})
        if typ in row:raise ValueError(f'repeated {arm} {typ} in slot {s}')
        z=np.array(e['values'],dtype=float)
        if not np.isfinite(z).all() or z.shape!=((1,)if typ=='opening'else (3,)):raise ValueError(f'invalid {typ} at slot {s}')
        if typ=='opening' and not 0<=z[0]<=1:raise ValueError('opening range')
        row[typ]=z
    out=[]
    for (s,i),row in points.items():
        old=draft[s-1].reshape(2,-1)[i]
        arm=('left','right')[i]
        p,r,_=pose(i,old)
        if 'rotation'in row:r=link(*row['rotation'])
        if 'xyz'in row:p=row['xyz']
        if side=='x':
            # X target = wrist position, plus trained rotation slots in X's native convention.
            g=dict(slot=s,arm=arm,role='review_astra')
            if 'opening'in row:g['opening']=float(row['opening'][0])
            if 'xyz'in row:g['xyz']=(p-TOOL*r[:,0]).tolist()
            if 'rotation'in row:g['rot6d']=Rotation.from_quat(quat(r)).as_matrix()[:,:2].reshape(-1).tolist()
            out.append(g)
        elif side=='pi':
            if 'opening'in row:out.append(dict(slot=s,offset=7*i+6,values=row['opening'].tolist(),role='review_astra'))
            if 'xyz'in row or 'rotation'in row:
                q,ep,er=ARMS[i].ik(p,r,old[:6],pad=TOOL,max_iter=64)
                if not np.isfinite([*q,ep,er]).all() or ep>.003 or er>.03:
                    raise ValueError(f'{arm} slot {s} unreachable. Residual {ep*1000:.1f} mm, {er:.3f} rad. Adjust orientation or approach.')
                out.append(dict(slot=s,offset=7*i,values=q.tolist(),role='review_astra'))
        else:raise ValueError(side)
    return out
def pi_unpack(requests):
    # The 182 evaluation protocol capped goals at four. The network itself accepts all valid slots.
    import numpy as np
    data=np.zeros((len(requests),160,14),dtype=np.float32)
    bits=np.zeros_like(data,dtype=bool)
    rows=[]
    for i,req in enumerate(requests):
        a=req['gar']
        if a['channel'] not in STYLE.values() or a['available']!=len(a['goals']):raise ValueError('bad request')
        for goal in a['goals']:
            k=goal['slot'];c=goal['offset'];w={0:6,6:1,7:6,13:1}[c]
            v=np.asarray(goal['values'],dtype=np.float32)
            if type(k)!=int or not 1<=k<=160 or v.shape!=(w,) or not np.isfinite(v).all():raise ValueError('invalid point')
            if bits[i,k-1,c:c+w].any():raise ValueError('duplicate point')
            bits[i,k-1,c:c+w]=True
            data[i,k-1,c:c+w]=v
        rows.append(dict(budget=160*4,count=len(a['goals']),cells=int(bits[i].sum())))
    return data,bits,rows
