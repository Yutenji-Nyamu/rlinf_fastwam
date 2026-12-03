"""Turn the completed natural-success pilot into a readable, loader-checked sample."""
import json,os,subprocess,sys,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
py='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
agent='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
env=dict(os.environ,**json.loads((b/'inference-environment.json').read_text()))
env.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
if '--launch' in sys.argv:
    log=(b/'results/natural-pilot-label.log').open('a')
    proc=subprocess.Popen([py,'-uB',str(b/'ops/label_natural_pilot.py')],env=env,cwd=b/'rpent',
                          stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps(dict(pid=proc.pid,gpu=False)));raise SystemExit

out=d/'natural-pilot-labeled';out.mkdir(exist_ok=True)
run=d/'natural-rollouts/click_bell/seed-100000'
episode=json.loads((run/'done.json').read_text());assert episode['status']=='natural_success'
selected=out/'accepted-pilot-episodes.json'
selected.write_text(json.dumps(dict(complete=True,scope='one_completed_natural_success_pilot',
                                    episodes=[episode]),indent=2))
cpu={**env,'PYTHONPATH':str(b/'rlinf'),'HF_HUB_OFFLINE':'1'}
def call(argv,which_env=cpu):subprocess.run(argv,cwd=b/'rpent',env=which_env,check=True)
if not (out/'source_manifest.json').exists():
    call([py,'-uB',str(b/'data/prepare_collected_successes.py'),'--collection',str(selected),
          '--expert-manifest',str(d/'source_manifest.json'),'--output',str(out)])
call([agent,'-uB',str(b/'data/robotwin50_annotate.py'),'--root',str(out),
      '--source-cache',str(b/'robotwin-source-cache'),'--workers','1'],env)
joint=out/'joint'
call([py,'-uB',str(b/'data/robotwin50_pipeline.py'),'build','--manifest',str(out/'source_manifest.json'),
      '--annotations',str(out/'annotations'),'--output',str(joint),'--resume'])
config=b/'training/config/sidney_natural_pilot_loader.yaml'
config.write_text('defaults:\n  - sidney_visual_acceptance\n  - _self_\ndata:\n  train_data_paths: '+str(joint)+'\n')
loader=b/'results/natural-pilot-loader.json'
call([py,'-uB',str(b/'training/verify_sft.py'),'--config',str(config),'--mode','data','--output',str(loader)])

import numpy as np
from PIL import Image,ImageDraw
policy=run/'policy';inputs=policy/'policy_inputs'
with np.load(inputs/'call-000001.npz',allow_pickle=False) as z:
    actual_input=z['main_images'][0].copy();state=z['states'][0].tolist()
raw=Image.open(policy/'initial-head.png').convert('RGB')
last=sorted(policy.glob('chunk-*-after-head.png'))[-1]
canvas=Image.new('RGB',(960,268),'white');draw=ImageDraw.Draw(canvas)
for i,(label,img) in enumerate([('Initial observation',raw),('Actual marked VLA input',Image.fromarray(actual_input)),
                              ('Native success after 120 actions',Image.open(last).convert('RGB'))]):
    draw.text((i*320+5,6),label,fill='black');canvas.paste(img.resize((320,240)),(i*320,28))
canvas.save(b/'results/natural-bell-example.png')
steps=[json.loads(s) for s in (policy/'native_steps/policy/steps.jsonl').read_text().splitlines()]
with np.load(policy/'native_steps/policy'/steps[0]['arrays'],allow_pickle=False) as z:
    action=z['action14'].tolist()
result=dict(time=time.time(),episode=episode,source='natural_agent_vla_success',controlled_perturbation=False,
            request=json.loads((policy/'request.json').read_text()),first_state14=state,first_action14=action,
            input_metadata=json.loads((inputs/'call-000001.json').read_text()),
            labels=json.loads((out/'annotations/click_bell/episode_000000.json').read_text()),
            build=json.loads((joint/'SAMPLE_COMPLETE.json').read_text()),loader=json.loads(loader.read_text()))
(b/'results/natural-bell-example.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(dict(sample=str(b/'results/natural-bell-example.json'),frames=len(steps),native_success=True)))
