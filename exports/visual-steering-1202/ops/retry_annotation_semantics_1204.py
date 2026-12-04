"""One background lane rechecks the 94 unresolved episodes with retained evidence."""
import json,os,subprocess,time,sys
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
for name in ['robotwin50_annotate.py','annotation_motion.py','robotwin50_language.py']:
    p=b/'data'/name;compile(p.read_text(),str(p),'exec')
sys.path.insert(0,str(b/'data'))
# Meaningful regression: a completed idle interval needs no invented acting arm.
from robotwin50_language import validate_labels
label=dict(task='test',episode_index=0,provenance=dict(method='test',source_url='test'),segments=[dict(start_frame=0,end_frame=0,instruction='Keep the completed scene still.',arms=[],verified_events=[],operation_points=[])])
validate_labels(label,'test',0,1)
label['segments'][0]['verified_events']=[dict(arm='left',kind='grasp',native_frame=0)]
try:validate_labels(label,'test',0,1)
except ValueError:pass
else:raise AssertionError('An event with no acting arm must remain invalid')
env={**os.environ,**json.loads((b/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
cmd=['/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python','-uB',str(b/'data/robotwin50_annotate.py'),'--root',str(d),'--source-cache',str(b/'robotwin-source-cache'),'--request-list',str(d/'semantic-review-1204.json'),'--resume-evidence','--workers','1']
with (d/'annotation-semantic-retry-1204.log').open('w') as log:
    proc=subprocess.Popen(cmd,cwd=b/'rpent',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(time=time.time(),pid=proc.pid,episodes=94,workers=1,check_idle_interval='passed',command=cmd)
(d/'annotation-semantic-retry-1204-launch.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
