"""Use the existing RPent agent loop and record its naturally occurring VLA execution."""
from __future__ import annotations
import argparse
import functools
import hashlib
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
    if os.environ.get('RPENT_SHARED_POLICY') == '1':
        # Keep each episode's exact input beside its actions when the policy
        # server is shared. Random inputs depend on episode/call, not arrival.
        import numpy as np
        from robots.robotwin.pi05 import Pi05VLAClient, policy_input
        from robots.robotwin.visual_guidance import RECEIPT_KEY, record_policy_input

        def shared_infer(self, observation):
            index = getattr(self, '_collection_call', 0) + 1
            self._collection_call = index
            packed = policy_input(observation)
            record_policy_input(output/'policy_inputs', index, packed, packed.get(RECEIPT_KEY))
            identity = f'{args.task_name}:{args.seed}:{index}'
            request = dict(task=args.task_name, seed=args.seed, call=index,
                noise_seed=int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], 'big') % (2**63-1))
            packed['_collection_request'] = request
            result = self.predict(packed)
            actions = np.asarray(result['action'], dtype=np.float64)
            if actions.shape != (50, 14) or not np.isfinite(actions).all() or result['request'] != request:
                raise RuntimeError('Shared policy response did not match its episode/request')
            write_json(output/'policy_inputs'/f'call-{index:06d}-result.json',
                       {k:v for k,v in result.items() if k!='action'})
            return actions

        Pi05VLAClient.infer = shared_infer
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
    finished_normally=False
    try:
        result=agent_smoke.main()
        finished_normally=result in (None,0)
        return result
    finally:
        actions=save_policy_actions(records,output)
        status_path=output/'policy-result.json'
        status=json.loads(status_path.read_text()) if status_path.exists() else {}
        write_json(output/'collection.json',dict(task=args.task_name,seed=args.seed,
            source='natural_agent_vla_rollout',controlled_perturbation=False,
            policy_actions=len(actions),tool_calls=calls[0],policy_status=status,
            run_finished_normally=finished_normally,
            native_steps=str(records)))


if __name__=='__main__':raise SystemExit(main())
