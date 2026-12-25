from pathlib import Path
import sys,json,numpy as np
T,M,J=map(Path,sys.argv[1:]); G=M.parent;D=M/'dense158'; H=G/'handoff170'; O=H/'style-selection159';sys.path[:0]=[str(T),str(M)]

from response159 import cases,projection
from collections import defaultdict
a=defaultdict(list)
z=np.load(H/'gar170-one-global_step_100000-follow.npz')
for name,ref,j,arm,rgb,state,paths in cases():
    dk=min(len(paths[0]),len(paths[1]))
    e=(paths[1][:dk,arm]-paths[0][:dk,arm]).astype('d')
    power=(e**2).sum(1)
    v=np.stack([z[name+'-'+str(i)][:dk,arm]for i in (0,1)])
    p=(v[1]-v[0])
    gain=projection(p[j],e[j])
    noise=(np.square(v[0]-paths[0][:dk,arm])+np.square(v[1]-paths[1][:dk,arm]))*.5
    a[ref['stage']].append(dict(name=name,frame=int(j+1),change=int((np.rad2deg(abs(e)).max(1)>=1).sum()),
           gap=float(np.rad2deg(abs(e[j])).max()),goal_energy=float(power[j]),action_deg=float(np.rad2deg(np.sqrt(power.mean()/6))),
           focus=int(ref['focus'][1]-ref['focus'][0]+1),gain=gain,portion=float(power[j]/power.sum()),
           strength=float(100*noise[j].sum()/noise.sum()),duration=dk))
print('REPORT172',json.dumps({k:{u:round(float(np.median([i[u]for i in v])),6)for u in v[0]if u!='name'}for k,v in a.items()}))
