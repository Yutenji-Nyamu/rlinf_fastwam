"""Use the existing RPent agent loop and record its naturally occurring VLA execution."""
from __future__ import annotations
import argparse
import functools
import json
import os
import signal
from pathlib import Path
import sys

from robots.robotwin.primitives import RoboTwinPrimitives
from behavior_recovery_smoke import save_policy_actions
from rpc_smoke import capture,write_json
import agent_smoke


def main():
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--task-name',required=True);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--task-config',default='demo_clean')
    args,_=parser.parse_known_args()
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True)
    records=output/'native_steps';records.mkdir(exist_ok=True)
    os.environ['RPENT_RECOVERY_RECORD_DIR']=str(records)
    os.environ['RPENT_PI05_INPUT_RECORD_DIR']=str(output/'policy_inputs')
    write_json(output/'run.json',dict(task_name=args.task_name,task_config=args.task_config,seed=args.seed))
    original=RoboTwinPrimitives.pi05_act
    calls=[0]

    @functools.wraps(original)
    def recorded(self,*positional,**kwargs):
        instruction=kwargs.get('instruction') or self.env.last_info.get('task_language','')
        request=dict(instruction=instruction,guidance=kwargs.get('guidance'))
        if not (output/'request.json').exists():
            write_json(output/'request.json',request)
            capture(self,output,'initial')
        write_json(records/'phase.json',dict(phase='policy',instruction=instruction,
            original_instruction=instruction.split('\nCurrent instruction:')[0].removeprefix('Task goal: '),
            instruction_source='agent_current_subtask',task_name=args.task_name,task_config=args.task_config,
            seed=args.seed,requested_policy_guidance=kwargs.get('guidance')))
        result=original(self,*positional,**kwargs)
        index=calls[0];calls[0]+=1
        write_json(output/f'chunk-{index:03d}.json',dict(request=request,result=result.data))
        capture(self,output,f'chunk-{index:03d}-after')
        write_json(output/'policy-result.json',self.status())
        return result

    RoboTwinPrimitives.pi05_act=recorded
    try:
        return agent_smoke.main()
    finally:
        actions=save_policy_actions(records,output)
        status_path=output/'policy-result.json'
        status=json.loads(status_path.read_text()) if status_path.exists() else {}
        write_json(output/'collection.json',dict(task=args.task_name,seed=args.seed,
            source='natural_agent_vla_rollout',controlled_perturbation=False,
            policy_actions=len(actions),tool_calls=calls[0],policy_status=status,
            native_steps=str(records)))


if __name__=='__main__':raise SystemExit(main())
