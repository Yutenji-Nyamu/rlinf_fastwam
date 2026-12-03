"""Resume the observed TLS-interrupted CPU restore, reusing pinned archives."""
import datetime,json,os,subprocess
from pathlib import Path
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
old=json.loads((d/'restore-launch.json').read_text())
assert not Path(f"/proc/{old['pid']}").exists(), 'Original restore still exists'
receipt=d/'restore-resume-1203.json'
assert not receipt.exists(), 'Inspect the existing resumed restore first'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='1',
 HTTP_PROXY='http://127.0.0.1:7890',HTTPS_PROXY='http://127.0.0.1:7890',HF_HUB_DISABLE_XET='1')
with Path(old['log']).open('ab') as stream:
 stream.write(b'\n--- Resume after observed TLS EOF; reuse pinned archives ---\n');stream.flush()
 p=subprocess.Popen(old['argv'],env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
result=dict(pid=p.pid,argv=old['argv'],log=old['log'],gpu=False,
 resumed_at=datetime.datetime.now().astimezone().isoformat(),previous_pid=old['pid'])
receipt.write_text(json.dumps(result,indent=2));print(json.dumps(result))
