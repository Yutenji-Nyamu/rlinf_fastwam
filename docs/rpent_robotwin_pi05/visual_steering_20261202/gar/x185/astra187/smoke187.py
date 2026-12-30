import sys,os
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sides=['pi','x']
G=here.parents[1];M=G/'review146';X=M/'xlong186'
sys.path[:0]=[str(X/'evalext'),str(M/'five182')]
import evalworker,rollout182
from guided187 import pose,frame,read,PI,F
from free187 import convert,STYLE,pi_unpack
from tools183 import angles
from goals186 import sparse
for side in sides:
    folder=PI if side=='pi' else F/'autonomous'
    with np.load(folder/'0/5/816/tape.npz')as z:
        a=z['raw'][0]
        k=here/'packets'/('0-816-'+side)/'view-0.json'
        text=read(folder/'0/5/816/result.json')['text']
        packet,_=frame(text,0,700,z['images'][0],z['states'][0],a,z['intrinsic'][0],z['extrinsic'][0])
        assert packet==read(k)
        edits=[]
        for s in [12,32,72,90,112]:
            old=a[s-1].reshape(2,-1)[0];p,r,o=pose(0,old)
            for ty,vs in [('xyz',p.tolist()),('opening',[float(np.clip(o,0,1))]),('rotation',list(map(float,angles(r))))]:
                edits.append(dict(arm='left',slot=s,target=ty,values=vs))
        points=convert(side,a,edits)
        if side=='pi':
            data,bits,rec=pi_unpack([dict(gar=dict(channel=c,available=len(points),goals=points))for c in STYLE.values()])
            assert [j['count']for j in rec]==[10]*4 and int(bits.sum())==5*7*4
        else:
            data,bits=sparse(None,points)
            assert bits.sum()==5*10
        print('passed',side,'15 edits',len(points),flush=True)
    for respon in (here/'v2/spool').glob(f'1-152-{side}.*answer'):
        with np.load(folder/'1/5/152/tape.npz')as z:
            old=read(respon)
            print('152 actual',side,len(convert(side,z['raw'][0],old['edits'])),flush=True)
print('passed')
