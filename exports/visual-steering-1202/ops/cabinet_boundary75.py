"""Run the same intervention at a policy boundary to test late release."""
import sys,os
from pathlib import Path
from cabinet_release75 import api,check

if __name__=='__main__':
    sim=api();seed=int(sys.argv[2]);root=Path(sys.argv[1])
    src=sim['EVALUATION']/f'cabinet-fixed73-recenter-44500-cabinet-train-origin192-v1/formal/A/seed-{seed}'
    cut={223:250,1097:250,1954:250,1842:202}[seed]
    opts=([('carry',1.,i)for i in (2,5,9)]+[('carry',f,0)for f in (.7,.8,.9,1.1)]) if seed==1842 else [('release',f,h)for h in (0,)for f in (.06,.03,.1,.2,1.)]
    check(sim,root,src,seed,cut,opts,label='boundary75')
    os._exit(0)
