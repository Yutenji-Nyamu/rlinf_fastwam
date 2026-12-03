"""Two online diagnostic requests: same scene/text, only release cross changes."""
import json
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');s=b/'slot-06-1203'
assert not (s/'started.json').exists(), 'Do not mutate an executing slot'
jobs=json.loads((s/'commands.json').read_text())
assert not any(j['name'].startswith('marker-follow-') for j in jobs)
base=json.loads((b/'slot-05-1203/commands.json').read_text())[-1]
for side,x in [('left',110),('right',230)]:
 request=json.loads((b/'inference/replay_guidance_request.json').read_text())
 request['instruction']='Using the left arm, pick up the blue soap and place it at the marked release cross.'
 request['guidance']['release']=[x,188]
 path=s/f'follow-{side}-request.json';path.write_text(json.dumps(request,indent=2))
 job=json.loads(json.dumps(base));job.update(name=f'marker-follow-{side}',log=f'follow-{side}.log',environment=str(s/'inference-environment.json'))
 argv=job['argv'];argv[argv.index('--output-dir')+1]=str(b/f'results/marker-follow-{side}-1203')
 argv[argv.index('--request-json')+1]=str(path)
 jobs.append(job)
(s/'commands.json').write_text(json.dumps(jobs,indent=2))
print(json.dumps(dict(jobs=[j['name'] for j in jobs],scope='online diagnostic only; one formal SFT unchanged')))
