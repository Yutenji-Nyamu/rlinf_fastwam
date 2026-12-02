"""Build a reviewed source-only payload; no private logs, caches or credentials."""
from pathlib import Path
import io,json,tarfile
root=Path(__file__).resolve().parents[3];base=root/'exports/visual-steering-1202';paths=[]
for folder in ['inference','training']:
 for p in (base/folder).iterdir():
  if p.is_file() and p.suffix in ['.py','.sh','.md','.txt','.json']:
   paths.append(p)
paths+=list((base/'training/config').glob('*.yaml'))
for n in ['build_visual_pair.py','inspect_schema.py','recover_sources.py','relabel_g2.py','run_prepare.sh','README.md']:
 paths.append(base/'data'/n)
for n in ['build_public_payload.py','activate_formal_queue.py','formal_before_expo.py','prepare_formal_hook.py','verify_formal_hook.py','pose_job.py','prepare_slot.py','prepare_scope.py','configure_slot.py','prepare_retry_slot.py','prepare_sft_command.py']:
 paths.append(base/'ops'/n)
paths.append(base/'README.md')
docs=root/'docs/rpent_robotwin_pi05/visual_steering_20261202'
for n in ['02_EXISTING_STACK.md','03_LITERATURE_AND_CHOICES.md','04_BASELINE_AND_ENGINEERING_TREE.md','06_RECOVERY_SOURCES.md','07_RECOVERY_SANDBOX_PLAN.md','08_RECIPE_SOURCE_MATRIX.md','RESEARCH_CAVEATS.md']:
 paths.append(docs/n)
paths+=list((base/'public').glob('*')) if (base/'public').exists() else []
out=base/'source-payload.tar.gz'
with tarfile.open(out,'w:gz') as t:
 for p in paths:
  data=p.read_bytes()
  if p.suffix in ['.py','.sh','.md','.txt','.json','.yaml']:
   data=data.decode('utf-8-sig').replace('\r\n','\n').encode('utf-8')
  name=p.relative_to(root).as_posix();assert 'private' not in name and 'upstream' not in name
  item=tarfile.TarInfo(name);item.size=len(data);item.mode=0o644;t.addfile(item,io.BytesIO(data))
manifest={'files':[p.relative_to(root).as_posix() for p in paths],'bytes':out.stat().st_size}
(base/'source-payload-manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'files':len(paths),'bytes':out.stat().st_size}))
