"""Camera, state and tool interfaces. Templates are read from separately pinned upstream repos."""
import json,math
from pathlib import Path
import numpy as np
from command183 import pear_dict,pear_values
from tools183 import angles,ORIGIN,WORLD,pear_state,link

def point(x,kind):
    if kind=='pear':return (WORLD@x*100-ORIGIN).round(1).tolist()
    return np.round(x,3).tolist()
def fast_state(poses):
    out={}
    for s,(x,r,g) in zip(('left','right'),poses):
        a=angles(r)
        out[s]=dict(xyz=point(x,'fast'),pitch=round(a[0],1),yaw=round(a[1],1),roll=round(a[2],1),opening=round(float(g),3))
    return out
def inventory(geometry,kind):
    if geometry is None:return ''
    coords={name:point(x,kind) for name,x in geometry.items()}
    if kind=='pear':
        return ('Fixed head camera measurements at reset in robot cm, position triples [x,y,z]: '+json.dumps(coords)+
            '. Object center, horizontal drawer handle and closed tray floor center respectively. '
            'Sliding joint stroke 16 cm toward -x. Rail is at z=10.2. The block is about 5 cm wide. '
            'For the bar the fingers should close vertically, with the wrist pointing forward. '
            'The left arm works on the block and the right can hold the drawer open. '
            'An open gripper has width 9, a fully closed one width 0. Report changes, not targets.')
    return ('The calibrated head camera measured these initial world xyz in metres: '+json.dumps(coords)+
        '. The object is a small cube, width about 0.05, on a table at z=0.715. The horizontal bar is centered at handle. '
        'drawer denotes the closed tray floor center. Pull axis -y, stroke 0.16 m. Front rail height z=0.867. '
        'The left arm can take the object from above, the right can hold the bar. For a forward grip with vertical fingers use pitch=0,yaw=0,roll=-90. '
        'For a downward approach use pitch=90,yaw=0,roll=0. Max reachable downward pad height over the open tray is 0.90 m.')
def system(src,kind,task,info):
    src=Path(src)
    facts=inventory(info,kind)
    if kind=='pear':
        root=src/'pear/pear/envs'
        template=(root/'system_prompt.md').read_text()
        detail=(root/'robodojo/environment_prompt.md').read_text()
        detail=detail[:detail.index('Ending:')]+('Ending:\nThe episode ends on release inside the open drawer. No homing is required.\n\n')+detail[detail.index('Answer format:'):]
        env=detail.strip()+'\n'+facts
        return template.replace('{environment}','## ENVIRONMENT\n\n'+env+'\n\n').replace('{instruction}',task)
    root=src/'fast/harness/prompts/robotwin'
    world=(root/'02_world.rgb.md').read_text()
    api=(root/'03_api.rgb.md').read_text().split('Seeing and measuring')[0]
    return ('You operate two ARX X5 arms in RoboTwin 2.0 using direct Python robot calls. '
          'The current pictures are supplied. Use a single Python code block of consecutive numeric robot.goto, '
          'robot.gripper, robot.wait calls with literal arguments. No imports, no loops and no sensing calls. '
          'Each command finishes before the next begins. Use metres and degrees. '
          'Explicitly set all angles on absolute moves. Write the complete program to finish the instruction.'
          '\n'+world+'\n'+api+'\n'+facts+'\nTask: '+task)
def request(kind,poses,images=True,feedback=''):
    if kind=='pear':
        state=json.dumps(pear_dict(pear_values(poses)))
        reminder='The current camera frames follow. End your response with one json block containing the next action.' if images else 'Use the latest state and the initial images. Give only the next action JSON.'
    else:
        state='Measured state '+json.dumps(fast_state(poses))
        reminder='Write the motion program with robot tool calls. Use only the provided motion API.'
    return state+'\n\n'+(feedback+'\n' if feedback else '')+reminder
