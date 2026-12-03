"""Verify the official pinned final archive, then resume the existing CPU job."""
import hashlib,json,os,subprocess
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
coverage=json.loads((b/'data/ROBOTWIN50_COVERAGE.json').read_text())
row=next(row for row in coverage['tasks'] if row['task']=='stack_bowls_two')
revision='9dc9299c163db059931898a9f0852098a61155a1'
target=d/'source'/revision/row['archive']['path']
incoming=target.with_suffix('.zip.from-local')
assert target.resolve().is_relative_to((d/'source').resolve())
assert not target.exists()
assert incoming.stat().st_size==row['archive']['bytes']
digest=hashlib.sha256()
with incoming.open('rb') as stream:
 for block in iter(lambda:stream.read(8*1024*1024),b''):
  digest.update(block)
assert digest.hexdigest()==row['archive']['lfs']['oid']
old=json.loads((d/'restore-resume-1203.json').read_text())
assert not Path(f"/proc/{old['pid']}").exists(), 'Previous restore still exists'
incoming.replace(target)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='1',HF_HUB_DISABLE_XET='1')
with (d/'restore.log').open('ab') as stream:
 stream.write(b'\n--- Final archive restored from official local download, SHA256 matched ---\n');stream.flush()
 p=subprocess.Popen(old['argv'],env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
result=dict(pid=p.pid,argv=old['argv'],gpu=False,last_archive=str(target),
 bytes=target.stat().st_size,sha256=digest.hexdigest(),pinned_sha256_match=True,
 provenance='Official HF pinned URL downloaded on local host after SZ1 TLS EOF')
(d/'restore-final-launch.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
