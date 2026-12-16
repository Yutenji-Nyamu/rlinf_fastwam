"""At the first different command, replay the two recorded batch widths with a single model."""
import sys,json
from pathlib import Path
import numpy as np
from sim_trial_twin import EVALUATION
from size_runtime import setting
from size_policy_service import SizePolicy,batched_pi05

def read(f):
    return json.loads(f.read_bytes())

def run(root):
    report={}
    def case(tag,seed):
        return EVALUATION/f'cabinet-{tag}-cabinet-train-origin192-v1/formal/A/seed-{seed}'
    tags=['regrasp50k-best','recenter-best']
    init=read(case(tags[1],563)/'initial.json')
    svc=SizePolicy(Path(init['checkpoint']),Path(setting('--pi05-rlinf-repo')),0,16,0,root/'policy.jsonl')
    try:
        for seed,tick,n,m in read(root/'requests.json'):
            a,b=[case(tag,seed) for tag in tags]
            chunks=[json.loads(l) for l in (a/'chunks.jsonl').read_text().splitlines()]
            event=next(v for v in chunks if v['start']==tick)
            left,right=[dict(np.load(d/f'input-{tick:04}.npz')) for d in (a,b)]
            assert all(np.array_equal(left[k],right[k]) for k in ('model_head','wrists','state'))
            assert event['route']==['task']
            req=dict(main_images=left['model_head'][None],wrist_images=left['wrists'][None],
                     extra_view_images=None,states=left['state'][None],task_descriptions=[event['instruction']],
                     **{batched_pi05.REQUEST_KEY:dict(seed=seed,call=tick//50+1,noise_seed=event['noise_seed'],prompt_route=['task'])})
            def act(width):
                return svc._predict_group([req]*width)[0]['action']
            a1,b1,a2=act(n),act(m),act(n)
            diff=lambda x,y:float(np.abs(x-y).max())
            refs=left['actions'],right['actions']
            report[seed]=dict(tick=tick,old=n,new=m,repeat=diff(a1,a2),old_max=diff(a1,refs[0]),
                    new_max=diff(b1,refs[1]),old_new=diff(*refs),change=diff(a1,b1),
                    rms_deg=float(np.degrees(np.mean((a1-b1)[:,[0,1,2,3,4,5,7,8,9,10,11,12]]**2)**.5)))
            (root/'replay.json').write_text(json.dumps(report,indent=2))
        # Same state AND same replanning time. Vary only the active prompt at B=1.
        output={}
        for uid,runs in json.loads((root/'pair.json').read_text()).items():
            seed=int(uid)
            tick=runs['recenter-best']['rec']
            if tick is None:continue
            folder=case(tags[1],seed)
            plans=list(map(json.loads,(folder/'chunks.jsonl').read_text().splitlines()))
            call,event=next((j,k)for j,k in enumerate(plans,1)if k['start']==tick)
            row=dict(np.load(folder/f'input-{tick:04}.npz'))
            assert event['route']==['recenter','task']
            def plan(route):
                req=dict(main_images=row['model_head'][None],wrist_images=row['wrists'][None],
                   extra_view_images=None,states=row['state'][None],task_descriptions=[event['instruction']],
                   **{batched_pi05.REQUEST_KEY:dict(seed=seed,call=call,noise_seed=event['noise_seed'],prompt_route=route)})
                return svc._predict_group([req])[0]['action']
            one=plan(['task'])
            two=plan(event['route'])
            np.savez(root/f'candidate-{seed}.npz',one=one,two=two)
            output[seed]=dict(tick=tick,max_error=diff(two,row['actions']))
            (root/'altpolicy.json').write_text(json.dumps(output))
    finally:
        svc.batches.close()

if __name__=='__main__':run(Path(sys.argv[1]))
