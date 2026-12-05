"""Install the reviewed CPU-only contact fixes and refresh the waiting finisher."""
import json,os,signal,subprocess,sys,tarfile,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
with tarfile.open(B/'contact-review-evening-1205.tar.gz') as tar:
 for item in tar:
  dest=B/item.name
  assert item.isfile() and dest.resolve().is_relative_to(B.resolve())
  assert item.name.startswith(('data/','ops/','gallery/'))
  dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(tar.extractfile(item).read())
sys.path.insert(0,str(B/'data'))
from review_versions import review_is_current
subprocess.run(['/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python','-B','-m','unittest','test_handover_refinement','test_refine_receiver_stage'],cwd=B/'data',env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},check=True)
configs={c['name']:c for c in json.loads((D/'source_manifest.json').read_text())['sources']}
changed=[]
for task in ['handover_mic','handover_block','put_bottles_dustbin']:
 for p in (D/'annotations'/task).glob('episode_*.json'):
  r=D/'target-review-1205'/task/p.name;record=json.loads(r.read_text()) if r.exists() else {}
  label=json.loads(p.read_text())
  if review_is_current(record,label,configs[task]):continue
  label['target_review_pending']='Receiving-contact revision requires stage separation and wrist evidence.'
  temp=p.with_suffix('.contact-next');temp.write_text(json.dumps(label,ensure_ascii=False,indent=2));temp.replace(p)
  changed.append([task,p.name])
# A currently running targeted worker is preserved; the finisher waits for it.
cpid=2568981;contact=Path('/proc')/str(cpid)
assert not contact.exists() or b'start_contact_generalization_1205.py' in (contact/'cmdline').read_bytes()
(B/'results/contact-generalization-1205.json').write_text(json.dumps(dict(pid=cpid,workers=2,model='gpt-6.1-terra',effort='medium',time=time.time())))
fp=4099970;proc=Path('/proc')/str(fp)
if proc.exists():
 assert b'finish_target_errors_1205.py' in (proc/'cmdline').read_bytes()
 children=(proc/'task'/str(fp)/'children').read_text().strip()
 assert not children,'Finisher already executing work; do not interrupt it.'
 os.kill(fp,signal.SIGTERM)
subprocess.run(['/usr/bin/python3',str(B/'ops/finish_target_errors_1205.py')],check=True)
result=dict(time=time.time(),pending_revised_contacts=len(changed),preserved_targeted_pid=cpid,changes=changed)
(B/'results/contact-deploy-1205.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='changes'}))
