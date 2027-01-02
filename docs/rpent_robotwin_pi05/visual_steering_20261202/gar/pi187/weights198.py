"""Publish the six individually identified GAR checkpoints. Reuse existing SHA256 objects."""
from vault198 import *
from modelscope.hub.api import HubApi,ModelScopeConfig
import fcntl
ROOT='experts/put_object_cabinet/'
REF='https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/a2a24fc272e684c63415ad36f2b358a956610a3e/docs/rpent_robotwin_pi05/visual_steering_20261202/gar/'
RUNS={'gar143-one':('gar143-one','90_run143.md','One-step drawer policy with varying guide counts.'),
      'gar149a-one':('gar149a-one','103_queue149.md','Regrasp recovery training from the same 50k expert.'),
      'gar152-one':('gar152-style','116_style152.md','Normal, fast, careful and lift_high from the 48k policy.')}
PT='actor/model_state_dict/full_weights.pt'
def retry(fn):
 for i in range(6):
  try:return fn()
  except Exception as e:
   print('retry',type(e).__name__,str(e).split('http')[0][:75],flush=True)
   if i==5:raise
   time.sleep(3+4*i)
def main():
 api=HubApi(endpoint=EP)
 need(ModelScopeConfig.get_user_info()[0]=='yutenjiNyamu' and api.get_cookies(cookies_required=True))
 files=read(O/'weights.json')
 need(len(files)==6)
 current=retry(lambda:model(api))
 need(current['model.safetensors'][0]=='9a5381c3260fc58fdb4b90d17b93f9090bcbfbcd8e0287f9bf2acea2477a2bc3')
 queue=[];out={}
 for key,(i,h) in files.items():
  run,step=key.split('/');alias,ref,note=RUNS[run]
  need(step in ['30000','45000'])
  d=MODELS/run/'checkpoints'/('global_step_'+step)
  p=d/PT
  need(ident(p)==i and len(h)==64)
  prefix=ROOT+alias+'-'+step+'/'
  found=[k for k,v in current.items() if v==[h,i[2]]]
  target=found[0] if found else prefix+PT
  out[key]={'object':target,'sha256':h,'bytes':i[2],'source':REF+ref}
  if target!=prefix+PT:continue
  queue.append((target,p,h,i[2],i))
  info=read(d/'size_policy.json')
  policy={k:Path(str(info[k])).name for k in ['kind','gar_format','update_scope','base_model','trained_from','gar_parent']}
  policy.update(step=int(step),gar_guided=info['gar_guided'])
  need(policy['gar_guided'] is True and policy['kind']=='full' and int(info['step'])==int(step))
  md=fr"""# {alias} step {step}

{note} Historical single-task inference checkpoint. Load the public pi05 RoboTwin base at this repository root, then apply this action expert following the [original recipe]({REF+ref}). The 30k files are intermediate snapshots and 45k files are evaluation candidates. Use the original training configuration for the run. The optimizer and data are separate.

Weight SHA256 \`{h}\`
"""
  for name,data in [('size_policy.json',json.dumps(policy,indent=2,sort_keys=True)+'\n'),('README.md',md)]:
   f=O/(alias+'-'+step+'-'+name)
   f.write_text(data)
   queue.append((prefix+name,f,dig(f),f.stat().st_size,None))
 put(O/'model-plan.json',out)
 for target,f,h,n,i in sorted(queue,key=lambda x:x[-1] is None):
  def send():
   catalog=model(api)
   if target not in catalog:
    if i:need(ident(f)==i and [h,n] not in catalog.values())
    print(time.strftime('%H:%M:%S'),'upload',target,flush=True)
    api.upload_file(repo_id=REPO,repo_type='model',path_or_fileobj=str(f),path_in_repo=target,commit_message='Archive GAR '+target.split('/')[2]+' '+f.name,disable_tqdm=True)
    catalog=model(api)
   need(catalog[target]==[h,n],target)
   if i:need(ident(f)==i)
  retry(send)
  print(time.strftime('%H:%M:%S'),'verified',target,flush=True)
 put(O/'model-published.json',out)
if __name__=='__main__':
 with (O/'weight.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  main()
