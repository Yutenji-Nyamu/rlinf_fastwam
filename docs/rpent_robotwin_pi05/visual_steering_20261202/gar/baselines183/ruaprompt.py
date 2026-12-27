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
            'Sliding joint stroke 16 cm toward -x. Rail is at z=10.2, tabletop z=-5. The block is about 5 cm wide. '
            'A vertical pinch on the bar points forward with absolute (roll,pitch,yaw)=(-1.57,1.57,1.57). A top grasp has (0,0,1.57). Report changes in these angles. '
            'The left arm works on the block and the right can hold the drawer open. '
            'An open gripper has width 9, a fully closed one width 0. Report changes, not targets.')
    return ('The calibrated head camera measured these initial world xyz in metres: '+json.dumps(coords)+
        '. The object is a small cube, width about 0.05, on a table at z=0.715. The horizontal bar is centered at handle. '
        'drawer denotes the closed tray floor center. Pull axis -y, stroke 0.16 m. Front rail height z=0.867. '
        'The left arm can take the object from above, the right can hold the bar. For a forward grip with vertical fingers use pitch=0,yaw=0,roll=-90. '
        'For a downward approach use pitch=90,yaw=0,roll=0. Max reachable downward pad height over the open tray is 0.90 m.')
def workcell(geometry,kind):
    """A list of contact regions. No role for sim labels."""
    obj=geometry['object']
    bar=geometry['handle']
    stroke=np.array([0.,-.160,0.])
    opened=geometry['drawer']+stroke
    # Use the center of the open tray. Clearance is measured at the tool pads.
    facts={'bar when shut':bar,'bar at full stroke':bar+stroke,
           'block center':obj,'floor center at full stroke':opened,
           'over tray at full stroke':opened+np.array([0,0,.136])}
    values={name:point(x,kind)for name,x in facts.items()}
    if kind=='pear':
        return ('Geometry card from the reset head image. All xyz are absolute in the robot frame, in cm. '
          +json.dumps(values)+'\n'
          'The drawer moves 16 cm toward -x. The slim bar is horizontal. Only a vertical pinch grips it. '
          'The open drawer is not latched. The right gripper should keep holding the bar fully open during placement. '
          'At the forward home pose add +1.57 pitch for the right wrist to pinch it vertically. '
          'Obstacle constraints: the cabinet blocks a direct diagonal reach to the bar from home. '
          'To reach bar at reset safely, first move the OPEN right hand to bar front clearance '
          '(6 cm in front at the same height, vertical wrist). Only then move straight +x into contact. '
          'Do not close at clearance. The handle is accessible from the front, never from above. '
          'Top-down left grasp: from home add +1.57 roll. Cube overhead is only for clearance, 10 cm above the block. '
          'From that point descend vertically to cube at reset before closing. Never close at cube overhead. '
          'While holding the cube, lift straight up to transfer clearance to avoid collision with the drawer rim. '
          'Finger pad centers must clear the rim during transfer; over the open tray z=12.8 cm is reachable, z=15 cm exceeds the limit. '
          'A separate width change can close on contact. Open width 9 cm. Closed width 0 cm. '
          'Keep every unchanged quantity at delta 0. A target is absolute; return only the difference from the latest reading.')
    return ('Geometry card from the head image. Absolute xyz in world metres at the grip point: '
          +json.dumps(values)+'\n'
          'Left top grasp uses pitch=90,yaw=0,roll=0. Enter vertically from 0.10 m above the object. '
          'Only a vertical pinch on the horizontal bar can grip it: right pitch=0,yaw=0,roll=-90. '
          'The approach clearance is 0.06 m in front along -y. The slide travels 0.16 m toward -y. '
          'The open drawer is not latched. The right gripper should keep holding the bar fully open during placement. '
          'The wrist cannot reach z=0.915 m over the open tray. The rim requires z around 0.893 m during transfer. '
          'Keep separate gripper calls for contact. xyz always refers to the center between finger pads.')

def system(src,kind,task,info,mode='calibrated'):
    src=Path(src)
    facts=workcell(info,kind) if mode=='fixtures' else inventory(info,kind)
    if kind=='pear':
        root=src/'pear/pear/envs'
        template=(root/'system_prompt.md').read_text()
        detail=(root/'robodojo/environment_prompt.md').read_text()
        detail=detail[:detail.index('Ending:')]+('Ending:\nThe episode ends on release inside the open drawer. No homing is required.\n\n')+detail[detail.index('Answer format:'):]
        env=detail.strip()+'\n'+facts
        return template.replace('{environment}','## ENVIRONMENT\n\n'+env+'\n\n').replace('{instruction}',task)
    root=src/'fast/harness/prompts/robotwin'
    world=(root/'02_world.rgb.md').read_text()
    # Keep dry_run available to the agent, and avoid asking for preview-only calls.
    world='\n'.join(s for s in world.splitlines()if 'dry_run' not in s)
    api=(root/'03_api.rgb.md').read_text().split('Seeing and measuring')[0]
    api='\n'.join(s for s in api.splitlines()if 'robot.home(' not in s and 'dry_run=' not in s)
    return ('You operate two ARX X5 arms in RoboTwin 2.0 using direct Python robot calls. '
          'The current pictures are supplied. In the python tool give consecutive numeric robot.goto, '
          'robot.gripper, robot.wait calls with literal arguments. No imports, no loops and no sensing calls. '
          'Each command finishes before the next begins. Use metres and degrees. '
          'Explicitly set all angles on absolute moves. Make actual motions, not previews. Write the complete program to finish the instruction.'
          '\n'+world+'\n'+api+'\n'+facts+'\nTask: '+task+
          '\nEnd the response with one <tool_call> JSON object, for example '
          '<tool_call>{"name":"python","arguments":{"code":"print(robot.state())"}}</tool_call>. '
          'Change the code to your consecutive motion calls with escaped \\n separators. '
          'Close the code string and both JSON objects with "}} before </tool_call>. Use valid JSON double quotes. No markdown or XML parameters. '
          'Each turn is self-contained. The next user message supplies updated state and any available pictures.')
def request(kind,poses,images=True,feedback=''):
    if kind=='pear':
        state=json.dumps(pear_dict(pear_values(poses)))
        reminder='The current camera frames follow. End your response with one json block containing the next action.' if images else 'Use the latest state and the initial images. Give only the next action JSON.'
    else:
        state='Measured state '+json.dumps(fast_state(poses))
        reminder='Write your motion program in one python tool call. Use only the provided motion API.'
        if not images:reminder+=' Only the state was refreshed. The pictures are from the start.'
    return state+'\n\n'+(feedback+'\n' if feedback else '')+reminder
