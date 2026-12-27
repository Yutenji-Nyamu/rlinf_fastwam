"""Geometry and action-transport control experiment. The policy is deliberately absent."""
import numpy as np
import sys,os,json,traceback,math
from pathlib import Path
from world182 import init
import rtcase as rt
from physical import Episode
from calibration import locate
from command183 import parse_code,parse_delta,pear_values,pear_dict
from tools183 import pear_state,link

def diagnostic(obj,handle,drawer):
    top=obj+[0,0,.009]
    drop=drawer+[0,-.152,.12]
    return [('left',top+[0,0,.10],90,0),('left',top,90,0),('left','close'),
            ('right',handle-[0,.06,0],0,-90),('right',handle,0,-90),('right','close'),
            ('right',handle-[0,.16,0],0,-90),('left',top+[0,0,.15],90,0),
            ('left',drop+[0,0,.019],90,0),('left',drop,90,0),('left','open')]
def run(b,data,seed,mode,key):
    ep=Episode(b,seed,data,data/key/(mode+str(seed)))
    try:
        cal=locate(ep.frame()[0],data/'workcell.npz')
        for action in diagnostic(cal['object'],cal['handle'],cal['drawer']):
            arm=action[0];j=int(arm=='right')
            state=pear_values(ep.pads())
            if len(action)==2:
                msg=f"robot.gripper('{arm}', '{action[1]}')"
                change=np.zeros_like(state)
                change[j,6]=(-9. if action[1]=='close'else 9.)
            else:
                arm,p,pitch,roll=action
                msg=f"robot.goto('{arm}', {p.round(3).tolist()}, pitch={pitch}, yaw=0, roll={roll})"
                change=np.zeros_like(state)
                goal=pear_state(p,link(pitch,0,roll),1)
                change[j,:6]=goal[:6]-state[j,:6]
                change[j,3:6]=(change[j,3:6]+np.pi)%(2*np.pi)-np.pi
            if mode=='fast':cmd=parse_code(msg)[0]
            else:cmd=parse_delta(json.dumps(pear_dict(change)))
            try:
                ep.command(mode,cmd,.86)
                ep.log(cmd=cmd,state=pear_dict(pear_values(ep.pads())))
            except ValueError as ex:
                ep.log(error=str(ex),cmd=cmd);print('blocked',ex);break
            if ep.stopped():break
        ep.finish(model='none',diagnostic='RGB to '+mode+' tool check')
    finally:ep.close()
if __name__=='__main__':
    try:
        init()
        b=rt.bank()
        for s in sys.argv[4:]:run(b,Path(sys.argv[1]),int(s),sys.argv[2],sys.argv[3])
        sys.stdout.flush();os._exit(0)
    except BaseException:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
