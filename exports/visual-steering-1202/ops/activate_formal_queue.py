"""Install the reviewed SFT insertion in the existing EXPO waiter after acceptance."""
import hashlib,json,os,sys,time
from pathlib import Path

b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
owner=Path.home()/'deployment-20261128/fastwam-expo56'
source=Path.home()/'deployment-20261128/fastwam-expo47/q_owner.py'
sys.path.insert(0,'/data/chenyiteng/deployment-20261008/bc-signal-tau-v1/ops')
from common import same

reload=json.loads((b/'training/checkpoint-reload.json').read_text())
assert reload['matching_base_keys_and_shapes'] and reload['weight_difference_from_base_observed']
assert reload['exact_reload_from_full_weights'] and reload['exact_reload_tensor_count']==reload['weight_keys']
assert len(reload['training_state_files'])==2
checkpoint=Path(reload['loaded_model_path'])
complete=json.loads((checkpoint/'sft-complete.json').read_text());assert complete['step']==2
run=b/'training/runs/sidney_visual_acceptance-20261202T153126Z-989905'
outcome=json.loads((run/'outcome.json').read_text())
assert outcome['exit_code']==0 and outcome['cleanup_completed']
assert json.loads((b/'slot-04/result.json').read_text())['ok']
ident=json.loads((owner/'identity.json').read_text());assert same(ident)
assert 'paired_wait.py' in Path('/proc',str(ident['pid']),'cmdline').read_bytes().decode()
assert json.loads((owner/'status.json').read_text())['phase']=='WAIT_DOJO_56'
dataset=Path('/data/chenyiteng/datasets/visual-steering-20261202/a2b-clean100/BUILD_COMPLETE.json')
assert json.loads(dataset.read_text())['episodes']==100
original=source.read_bytes()
assert hashlib.sha256(original).hexdigest()=='1d379e121f84e997e8bc09afa62b7f333eceaf45c7629e3d9b4ab13e50087a4d'
candidate=(b/'ops/q_owner.candidate.py').read_bytes()
assert hashlib.sha256(candidate).hexdigest()=='8f9d14ac1096ada718331236adfcc460b0d9ca047d0fa28091c65a28be9c5b91'
accepted={'time':time.time(),'run':str(run),'checkpoint':str(checkpoint),'steps':2,
          'reload':str(b/'training/checkpoint-reload.json'),'physical_gpus':[5,6],
          'cleanup_completed':True}
(b/'training/ACCEPTED.json').write_text(json.dumps(accepted,indent=2))
plan={'enabled':True,'physical_gpus':[5,6],'configs':['sidney_language','sidney_visual'],
      'dataset_complete':str(dataset),'after':'current GRPO target 300',
      'then':'existing EXPO and its RLT successors','time':time.time()}
(b/'formal-queue.json').write_text(json.dumps(plan,indent=2))
backup=b/'ops/q_owner.before-visual-sft.py';assert not backup.exists();backup.write_bytes(original)
pending=source.with_name('q_owner.visual-sft.next');pending.write_bytes(candidate);os.replace(pending,source)
assert same(ident)
record={'time':time.time(),'enabled':True,'waiter_pid_unchanged':ident['pid'],
        'source':str(source),'source_sha256':hashlib.sha256(candidate).hexdigest(),
        'physical_gpus':[5,6],'sequence':['GRPO target 300','language SFT 50000','visual SFT 50000','existing EXPO','existing RLT'],
        'accepted':accepted,'formal_started':False}
(b/'results/formal-queue-armed.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
