"""Install the authorized natural-data queue behind GRPO and before the single SFT."""
import hashlib,json,tarfile,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
cache=b/'robotwin-source-cache';cache.mkdir(exist_ok=True)
with tarfile.open(b/'pinned-task-source.tar') as archive:
    assert all(not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in archive.getmembers())
    archive.extractall(cache,filter='data')
manifest=json.loads((d/'source_manifest.json').read_text())
for source in manifest['sources']:
    assert hashlib.sha256((cache/'envs'/f'{source["name"]}.py').read_bytes()).hexdigest()==source['source_sha256']
limits={s.split(':')[0]:int(s.split(':')[1]) for s in (cache/'task_config/_eval_step_limit.yml').read_text().splitlines() if s and not s.startswith('#')}
assert len(limits)==50
plan=dict(enabled=True,physical_gpus=[5,6],execution_gpu=5,output=str(d/'natural-rollouts'),source_cache=str(cache),
          episodes=[dict(task=task,seed=seed,native_step_limit=limits[task]) for seed in (100000,100001) for task in sorted(limits)],
          recovery_attempts=3,agent_timeout_seconds=1200,recovery_timeout_seconds=1500,teacher_collection_step_limit=10000,
          source_revision=manifest['sources'][0].get('source_revision'),
          sequence=['fresh GRPO 300','all50 natural collection and recovery','one joint visual-language SFT batch32','existing EXPO/RLT'],
          success_usage='retain natural successes and actual successful teacher segments; relabel with the same multimodal pipeline',time=time.time())
(b/'collection-queue.json').write_text(json.dumps(plan,indent=2))
p=b/'formal-queue.json';formal=json.loads(p.read_text());assert formal['configs']==['sidney_visual']
formal.update(collect_before_sft=True,global_batch_size=32,after='fresh FP32-master GRPO target 300',
              dataset_complete=str(d/'joint/BUILD_COMPLETE.json'))
p.write_text(json.dumps(formal,indent=2))
print(json.dumps(dict(collection_plan=str(b/'collection-queue.json'),episodes=len(plan['episodes']),
                     tasks=len(limits),source_hashes_verified=50,sequence=plan['sequence'])))
