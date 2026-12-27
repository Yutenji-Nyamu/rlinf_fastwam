"""Exercise the relative geometry conversion using a fixed test path only."""
from pathlib import Path
import sys,os,traceback,json
import numpy as np
from physical import Episode
from agent import options,start
from landmarks import deltas,sites
from calibration import locate
from command183 import parse_code,parse_delta,pear_dict

def diagnostic(ep,geom,kind,order):
    for item in order:
        delta=np.zeros((2,7))
        if isinstance(item,str):
            i,p=sites(geom)[item]
            delta[i,:6]=deltas(ep.pads(),geom)[item]
            side,ori=('right','pitch=0,yaw=0,roll=-90')if i else ('left','pitch=90,yaw=0,roll=0')
            program=f'robot.goto("{side}",{p.round(3).tolist()},{ori})'
        else:
            i,op=item
            side=['left','right'][i]
            delta[i,6]=9 if op=='open'else -9
            program=f'robot.gripper("{side}","{op}")'
        cmd=parse_code(program)[0] if kind=='fast' else parse_delta(json.dumps(pear_dict(delta)))
        ep.command(kind,cmd,.86)
        ep.log(item=item,cmd=cmd)
        if ep.stopped():break
def go(a):
    b=start(a)
    order=['bar front clearance','bar at reset',(1,'close'),'bar at full stroke',
          'cube overhead','cube at reset',(0,'close'),'cube transfer clearance',
          'open tray above rim','open tray center drop',(0,'open')]
    for seed in a.seeds:
        for mode in a.modes:
            ep=Episode(b,seed,a.data,a.root/(mode+'-'+str(seed)),False,False)
            try:
                geom=locate(ep.frame()[0],a.data/'workcell.npz')
                route=order if mode=='full' else order[:-2]+order[-1:]
                diagnostic(ep,geom,a.model,route)
                ep.finish(model='none',mode=mode,diagnostic='map-'+a.model)
            finally:ep.close()
if __name__=='__main__':
    try:go(options().parse_args());sys.stdout.flush();os._exit(0)
    except Exception:traceback.print_exc();sys.stderr.flush();os._exit(1)
