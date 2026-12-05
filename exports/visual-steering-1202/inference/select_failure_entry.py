"""Choose a recovery entry from actual failed policy frames, not artificial perturbations."""
import argparse,io,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from rpent.planner.codex import build_probe_config,run_probe_turn

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--task-source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();summary=json.loads((a.run/'collection.json').read_text())
    assert summary['source']=='natural_agent_vla_rollout' and summary['policy_status'].get('eval_success') is False
    steps=[json.loads(s) for s in (a.run/'native_steps/policy/steps.jsonl').read_text().splitlines()]
    count=len(steps);assert count>0
    frames=sorted(set(np.linspace(0,count-1,min(16,count),dtype=int).tolist()))
    images=[]
    for offset in range(0,len(frames),4):
        group=frames[offset:offset+4];canvas=Image.new('RGB',(720,len(group)*204),'white');draw=ImageDraw.Draw(canvas)
        for row,index in enumerate(group):
            draw.text((4,row*204+3),f'{index} executed actions BEFORE this image | head / left / right',fill='black')
            with np.load(a.run/'native_steps/policy'/steps[index]['arrays'],allow_pickle=False) as arrays:
                for col,key in enumerate(('head','left_wrist','right_wrist')):
                    canvas.paste(Image.fromarray(arrays[key]).resize((240,180)),(col*240,row*204+24))
        b=io.BytesIO();canvas.save(b,format='PNG');images.append(b.getvalue())
    prompt=f'''Inspect this REAL failed agent+VLA episode. No perturbation was injected.
Task and final result: {json.dumps(summary)}
Choose an observed state to start a recovery program, using prefix_steps as the number of already executed
policy actions before that state (0 <= prefix_steps < {count}). Prefer a displayed frame at or just before
the observed recoverable failure. State the actual failure mode and image evidence; do not manufacture an error.
If the object is irretrievably outside reach or recovery is unsupported by evidence, set recoverable=false.
This is a recovery-entry selection only. Do not generate synthetic labels or claim recovery success.
Pinned task source:\n{a.task_source.read_text()}'''
    schema={'type':'object','properties':{'recoverable':{'type':'boolean'},'prefix_steps':{'type':'integer'},
        'failure_mode':{'type':'string'},'evidence':{'type':'string'}},
        'required':['recoverable','prefix_steps','failure_mode','evidence'],'additionalProperties':False}
    from model_budget import probe_config
    config,selected=probe_config('failure_selection')
    result=json.loads(run_probe_turn(config,prompt=prompt,model=selected['model'],timeout_s=240,image_bytes=images,output_schema=schema))
    result['model_configuration']=selected
    assert 0<=result['prefix_steps']<count
    result.update(source_run=str(a.run),observed_frames=frames,source='actual_policy_failure')
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
