"""Reuse the audited SAPIEN scope, changing only its assigned card and paths."""
import hashlib,json,os,shutil
from pathlib import Path
base=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
old=Path('/data/chenyiteng/deployment-20261015/rpent-pi05-g4')
new=base/'graphics-scope';(new/'bootstrap').mkdir(parents=True,exist_ok=True);(new/'receipts').mkdir(exist_ok=True)
m=json.loads(Path('/data/chenyiteng/deployment-20261005/dojo-rlt-per-card-v1/scope-gpu5/scope.json').read_text())
assert m['physical_gpu']==5 and m['uid']==os.getuid()==1003
for k in ('marker','profile'):
 p=Path(m[k+'_path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==m[k+'_sha256']
for k,f in [('runtime','gpu_scope_runtime.py'),('bootstrap','sitecustomize.py')]:
 p=new/'bootstrap'/f;shutil.copyfile(old/'graphics-scope/bootstrap'/f,p);p.chmod(0o600)
 m[k+'_path']=str(p);m[k+'_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
m.update(receipts_dir=str(new/'receipts'),token='visual-steering-g5-20261202')
(new/'scope.json').write_text(json.dumps(m,indent=2));(new/'scope.json').chmod(0o600)
env=json.loads((old/'run-environment.json').read_text())
env.update(CUDA_VISIBLE_DEVICES='5',PYTHONPATH=str(new/'bootstrap')+':'+str(base/'rpent'),LD_PRELOAD=m['marker_path'],RLINF_OPENDW_GPU_SCOPE_MANIFEST=str(new/'scope.json'),CLUSTER_NAMESPACE='visual-steering-g5-20261202',RPENT_PI05_GUIDANCE_MODE='visual',RPENT_PI05_INPUT_RECORD_DIR=str(base/'results/policy-inputs'))
# The env uses its existing installed RLinf. The policy has a separate explicit
# --pi05-rlinf-repo; do not let the sibling SFT checkout shadow the env package.
env['RPENT_RLINF_ROOT']='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/lib/python3.11/site-packages'
env['CODEX_HOME']='/dev/shm/rpent-codex-1003-20261202-g5'
for key in ('HTTP_PROXY','HTTPS_PROXY','http_proxy','https_proxy'):env[key]='http://127.0.0.1:7890'
for key,name in [('TMPDIR','tmp'),('TRITON_CACHE_DIR','triton-cache')]:
 p=base/name;p.mkdir(exist_ok=True);env[key]=str(p)
(base/'inference-environment.json').write_text(json.dumps(env,indent=2));(base/'inference-environment.json').chmod(0o600)
print(json.dumps({'physical_gpu':5,'cuda':env['CUDA_VISIBLE_DEVICES'],'scope':str(new/'scope.json'),'environment':str(base/'inference-environment.json')}))
