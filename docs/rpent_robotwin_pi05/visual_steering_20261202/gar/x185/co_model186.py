"""Review one unexecuted draft. The only observations given to the planner are current images, current readout and unexecuted draft."""
import sys,shutil,subprocess,json,base64,time
from pathlib import Path
def obj(**kw):
    return {"type":"object","properties":kw,"additionalProperties":False,"required":list(kw)}
num={"type":"number"}
point=obj(slot={"type":"integer","minimum":1,"maximum":160},arm={"type":"string","enum":["left","right"]},target={"type":"string","enum":["opening","xyz"]},opening=num,x=num,y=num,z=num)
schema=obj(note={"type":"string"},decision={"type":"string","enum":["accept","edit"]},edits={"type":"array","items":point,"maxItems":4})
advice="""World x right y toward drawer z up. Each row gives time slot, left and right [x,y,z metres,pitch,yaw,roll degrees,opening fraction,u,v].
You are the robot supervisor. Accept a plausible plan that makes progress; a full episode can require multiple drafts. If a specific error is likely, request a minimal set of 1 to 4 targets for regeneration. Aim to leave objects INSIDE the drawer. Check crossing the front lip with enough height, retraction, and particularly that a carrying gripper opens fully **over the inside** before retracting. A late, partial or absent release can drag the object back out. Check grip while lifting. The other hand may be holding the handle. If a previous edit did its job, accept. Use target opening 1 for fully open or 0 for closed at the desired slot, or target xyz in metres for a waypoint. Fill unused numbers with zeros. Edits replace the prior constraints, include earlier targets again only if still needed. With accept use empty edits. Note one short observable issue or reason in Chinese."""
release_check="""\nRelease check used by the controller: an O marker means the command just crossed 0.5, not full release. While carrying into the drawer, if opening at O is below 0.9 and the object is at a reasonable placement point, request full opening at that O marker as a sparse correction so release need not wait until retraction. Assess the revised path for a prompt, full release and accept if plausible. This check applies to placement, not unladen motion."""
def plan(x,folder,model,calibrated=False,readback=False):
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'schema.json').write_text(json.dumps(schema))
    cmd=[shutil.which('codex.exe'),'exec','--ignore-user-config','--ephemeral','--skip-git-repo-check','--sandbox','read-only','--disable','apps','--disable','plugins','--disable','shell_tool','--disable','memories','--no-read-memories','--no-subagents','--web-search','disabled','--model',model,'--effort','low','--color','never','--json','--output-schema',str(folder/'schema.json')]
    for i,p in enumerate(x['images']):
        b=base64.b64decode(p,validate=True)
        assert b.startswith(b'\x89PNG') and len(b)<2000000
        img=folder/f'{i}.png';img.write_bytes(b);cmd+=['--image',str(img)]
    prompt='\n'.join((x['context'],advice+(release_check if calibrated else ''),x['plan'],'Prior decision and feedback '+json.dumps([x['prior'],x['issue']],ensure_ascii=False)))
    if readback:
        prompt+='\\nOn the FIRST placement draft ONLY use the O check. When reviewing a regenerated draft compare at the SAME requested slot and shortly afterward. A new O is merely the point where the gap passes half open and should not itself be made a new target. Accept a smooth release reaching near full within a few steps of the original target if the placement is plausible. If the grip is already open and an object sits slightly toward the back of a drawer, consider making a small forward (+y) adjustment to the handle position instead of an unnecessary regrasp. If a repeated edit is ineffective reassess all options; prefer executing progress over repeating an edit. Measured on this proposal: '+json.dumps(x.get("achieved",[]))
    (folder/'input.txt').write_text(prompt,encoding='utf8')
    start=time.monotonic()
    p=subprocess.run(cmd+['-'],cwd=folder,input=prompt.encode(),capture_output=True,timeout=160)
    msg=[];usage={}
    for line in p.stdout.splitlines():
        try:d=json.loads(line)
        except ValueError:continue
        if d.get('type')=='item.completed' and d['item']['type']=='agent_message':msg.append(d['item']['text'])
        if d.get('type')=='turn.completed':usage=d.get('usage',{})
        if d.get('type') in ('turn.failed','error'):print(str(d)[:150],flush=True)
    if p.returncode or len(msg)!=1:raise RuntimeError('no answer')
    out=json.loads(msg[0]);out.update(model=model,seconds=round(time.monotonic()-start,3),usage=usage)
    (folder/'response.json').write_text(json.dumps(out,ensure_ascii=False),encoding='utf8')
    out['edits']=[dict(arm=e['arm'],slot=e['slot'],**({'opening':e['opening']} if e['target']=='opening' else {'xyz':[e['x'],e['y'],e['z']]}))for e in out['edits']]
    return out
