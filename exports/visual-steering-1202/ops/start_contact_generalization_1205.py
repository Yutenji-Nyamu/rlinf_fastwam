"""Prioritize reported receiver contacts, then apply the same fix to both handover tasks."""
import concurrent.futures,json,os,subprocess,sys,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
if os.environ.get('CONTACT_GENERALIZATION_CHILD')!='1':
 env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(B/'rpent'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CONTACT_GENERALIZATION_CHILD':'1'}
 with (B/'results/contact-generalization-1205.log').open('w') as log:
  p=subprocess.Popen(['/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python','-uB',str(B/'ops/start_contact_generalization_1205.py')],cwd=B,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 receipt=dict(pid=p.pid,workers=2,model='gpt-6.1-terra',effort='medium',time=time.time())
 (B/'results/contact-generalization-1205.json').write_text(json.dumps(receipt));print(json.dumps(receipt))
else:
 sys.path[:0]=[str(B/'data'),str(B/'inference')];sys.path.append('/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/lib/python3.11/site-packages')
 from review_destination_points import review
 configs={c['name']:c for c in json.loads((D/'source_manifest.json').read_text())['sources']}
 priority=[('handover_mic',e) for e in [0,1,49,29,39]]+[('handover_block',24)]
 jobs=priority+[(t,e) for t in ['handover_mic','handover_block'] for e in range(50) if (t,e) not in priority]
 def one(job):
  try:
   r=review(configs[job[0]],job[1],D);return dict(task=job[0],episode=job[1],status=r['status'],render_review=r.get('render_review'),seconds=r.get('seconds'))
  except Exception as e:return dict(task=job[0],episode=job[1],status='error',error=repr(e))
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  for r in pool.map(one,jobs):print(json.dumps(r),flush=True)
 print(json.dumps(dict(complete=True,scope='all100_mic_and_block',time=time.time())),flush=True)
