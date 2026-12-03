"""Record completed source availability separately from unfinished labeling."""
import datetime,json
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
manifest=json.loads((d/'source_manifest.json').read_text())
assert manifest['complete'] and len(manifest['sources'])==50
transfer=json.loads((d/'restore-final-launch.json').read_text())
progress=[]
for line in (d/'full-prepare.log').read_text(errors='replace').splitlines():
 try: record=json.loads(line)
 except ValueError: continue
 if 'episode_index' in record: progress.append(record)
record=dict(observed_at=datetime.datetime.now().astimezone().isoformat(),
 source_complete=True,source_tasks=50,source_revision=manifest['revision'],
 archive_bytes=sum(x['provenance']['archive_bytes'] for x in manifest['sources']),
 tasks=[x['name'] for x in manifest['sources']],
 last_source_transfer={k:transfer[k] for k in ['last_archive','bytes','sha256','pinned_sha256_match','provenance']},
 prepare_observed_episodes=len(progress),prepare_observed_last=progress[-1] if progress else None,
 joint_ready=(d/'joint/BUILD_COMPLETE.json').exists(),
 next='Finish full preparation; annotate actual multimodal requests; ingest; build one full joint; original loader')
(b/'results/robotwin50-source-1203.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
