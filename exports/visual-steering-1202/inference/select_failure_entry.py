"""Choose a recovery entry from actual failed policy frames, not artificial perturbations."""
import argparse,io,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from rpent.planner.codex import build_probe_config,run_probe_turn

def mug_height_context(heights):
    """Describe observed falls before picking a replay start for a tabletop hang."""
    if len(heights)<2:return ''
    initial=heights[0][1]
    # The clean tabletop is about 740 mm high. A drop to less than half the
    # initial center height is evidence of a fall, far beyond normal regrasping.
    if all(z>=initial/2 for _,z in heights):return ''
    samples=', '.join(f'{index}={z}' for index,z in heights)
    return (f'\nThe simulator measured the mug center height (frame=height in mm): {samples}. '
            'The mug has fallen well below its initial tabletop. Pick the earliest observed mishandling '
            'while the mug is still reachable, before the fall. Use all three views.')

def focus_on_observed_fall(frames,height):
    """Exchange repetitive floor views for real frames within the observed fall interval."""
    heights=[height(index) for index in frames]
    if not heights or any(v is None for v in heights):return frames
    floor=[z<heights[0]/2 for z in heights]
    if not any(floor):return frames
    drop=floor.index(True)
    if not drop or not all(floor[drop:]):return frames
    left,right=frames[drop-1:drop+1]
    count=min(8,len(frames)-drop-2,right-left-1)
    if count<=0:return frames
    # Retain the original first low view, final view, and equally spaced later views.
    after=frames[drop:]
    after=[after[i] for i in np.linspace(0,len(after)-1,len(after)-count,dtype=int)]
    around=np.linspace(left,right,count+2,dtype=int).tolist()[1:-1]
    return sorted(frames[:drop]+around+after)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--task-source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();summary=json.loads((a.run/'collection.json').read_text())
    assert summary['source']=='natural_agent_vla_rollout' and summary['policy_status'].get('eval_success') is False
    steps=[json.loads(s) for s in (a.run/'native_steps/policy/steps.jsonl').read_text().splitlines()]
    count=len(steps);assert count>0
    frames=sorted(set(np.linspace(0,count-1,min(16,count),dtype=int).tolist()))
    heights={}
    def mug_height(index):
        if index not in heights:
            with np.load(a.run/'native_steps/policy'/steps[index]['arrays'],allow_pickle=False) as data:
                mug=json.loads(data['scene_points_json'].tobytes()).get('mug',{}) if 'scene_points_json' in data else {}
                pose=mug.get('pose_wxyz')
                heights[index]=round(float(pose[2])*1000) if pose is not None and np.isfinite(pose[2]) else None
        return heights[index]
    original_frames=frames
    if a.task_source.stem=='hanging_mug':
        frames=focus_on_observed_fall(frames,mug_height)
    images=[];mug_heights=[]
    for offset in range(0,len(frames),4):
        group=frames[offset:offset+4];canvas=Image.new('RGB',(720,len(group)*204),'white');draw=ImageDraw.Draw(canvas)
        for row,index in enumerate(group):
            draw.text((4,row*204+3),f'{index} executed actions BEFORE this image | head / left / right',fill='black')
            with np.load(a.run/'native_steps/policy'/steps[index]['arrays'],allow_pickle=False) as arrays:
                if a.task_source.stem=='hanging_mug' and mug_height(index) is not None:
                    mug_heights.append((index,heights[index]))
                for col,key in enumerate(('head','left_wrist','right_wrist')):
                    canvas.paste(Image.fromarray(arrays[key]).resize((240,180)),(col*240,row*204+24))
        b=io.BytesIO();canvas.save(b,format='PNG');images.append(b.getvalue())
    request=json.loads((a.run/'request.json').read_bytes())
    task_goal=(request.get('original_instruction') or request['instruction']).removeprefix('Task goal: ').split('\nCurrent instruction:',1)[0].strip()
    prompt=f'''Inspect this real failed agent+VLA episode. The complete task is: {task_goal}
Task, seed and native final result: {json.dumps({k:summary[k] for k in ('task','seed','policy_actions','policy_status')})}
Choose a displayed state in which a concrete error or unfinished subgoal has become visible and a repair is still possible.
When several frames show the same error, choose the first of them. For example, if a grasp topples a block and the arm later hovers for many frames, choose the first observed recoverable toppled state.
Use the last frame when it reveals a new actionable failure. Describe what went wrong and cite the frame and the object or gripper evidence.
prefix_steps is the number of policy actions already executed before that image. If no displayed failure state is recoverable, set recoverable=false.
This is a recovery-entry selection only. Do not generate synthetic labels or claim recovery success.
Pinned task source:\n{a.task_source.read_text()}'''
    height_evidence=mug_height_context(mug_heights)
    prompt+=height_evidence
    schema={'type':'object','properties':{'recoverable':{'type':'boolean'},'prefix_steps':{'type':'integer','enum':frames},
        'failure_mode':{'type':'string'},'evidence':{'type':'string'}},
        'required':['recoverable','prefix_steps','failure_mode','evidence'],'additionalProperties':False}
    from model_budget import probe_config
    config,selected=probe_config('failure_selection')
    result=json.loads(run_probe_turn(config,prompt=prompt,model=selected['model'],timeout_s=240,image_bytes=images,output_schema=schema))
    result['model_configuration']=selected
    if height_evidence:result['observed_mug_heights_mm']=mug_heights
    if original_frames!=frames:result['refocused_before_fall']=True
    assert result['prefix_steps'] in frames
    result.update(source_run=str(a.run),observed_frames=frames,source='actual_policy_failure')
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
