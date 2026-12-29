"""X186 sparse goals. Use as infer185.sparse; optional direct EE inputs need no IK."""
import operator
import numpy as np


def sparse(fk, goals):
    """1-based slot, RT2 EE xyz [m], X native interleaved rot6d, opening [0,1].

    A field that is not passed stays unconstrained. For old q waypoints keep
    the exact X185 FK and encode path, including its quaternion convention.
    """
    values = np.zeros((160,20),np.float32)
    bits = np.zeros_like(values,bool)
    if not goals:
        return values,bits

    def put(i,start,width,x):
        x = np.asarray(x,dtype=np.float32)
        sl = slice(start,start+width)
        if x.shape!=(width,) or not np.isfinite(x).all():
            raise ValueError('invalid goal vector')
        if bits[i,sl].any():
            raise ValueError('overlapping goals')
        values[i,sl] = x
        bits[i,sl] = True

    legacy = []
    for g in goals:
        i = operator.index(g['slot'])-1
        if not 0<=i<160:
            raise ValueError('slot outside 1..160')
        if 'offset' in g:
            if {'xyz','rot6d','opening'}.intersection(g):
                raise ValueError('send legacy and direct controls as separate goals')
            legacy.append((i,g['offset'],g['values']))
            continue
        c = {'left':0,'right':10}[g['arm']]
        if not {'xyz','rot6d','opening'}.intersection(g):
            raise ValueError('empty EE goal')
        if 'xyz' in g:
            put(i,c,3,g['xyz'])
        if 'rot6d' in g:
            put(i,c+3,6,g['rot6d'])
            # X decodes two interleaved columns by orthonormalization.
            u,v = values[i,c+3:c+9].reshape(3,2).T
            if np.linalg.norm(np.cross(u,v)) < 1e-6:
                raise ValueError('degenerate X rotation')
        if 'opening' in g:
            p = float(g['opening'])
            if not 0<=p<=1:
                raise ValueError('opening must be in [0,1]')
            put(i,c+9,1,[1-p])

    if legacy:
        from xmodel import encode
        q = np.zeros((len(legacy),14),np.float64)
        slices = {0:(0,9),7:(10,9),6:(9,1),13:(19,1)}
        for j,(_,off,row) in enumerate(legacy):
            if off not in slices or len(row)!=(1 if off in (6,13) else 6):
                raise ValueError('invalid legacy joint goal')
            q[j,off:off+len(row)] = row
        ee = encode(fk.ee(q))
        for j,(i,off,_) in enumerate(legacy):
            c,w = slices[off]
            put(i,c,w,ee[j,c:c+w])
    return values,bits
