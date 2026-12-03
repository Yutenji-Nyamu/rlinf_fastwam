"""Explicit source-only deployment payload for the existing data/SFT queue."""
from pathlib import Path
import tarfile
b=Path(__file__).resolve().parents[1]
names=['inference/agent_collect.py','inference/agent_smoke.py','inference/behavior_recovery_smoke.py',
       'inference/generate_teacher_program.py','inference/natural_collection_prompt.txt',
       'inference/select_failure_entry.py','inference/natural_failure_pipeline.py',
       'data/robotwin50_annotate.py','data/annotation_frames.py','data/robotwin50_native.py',
       'data/robotwin50_language.py','data/robotwin50_pipeline.py','data/prepare_collected_successes.py',
       'data/merge_joint_roots.py','ops/formal_before_expo.py','ops/before_sft_data.py']
out=b/'private/runtime-queue-source.tar'
with tarfile.open(out,'w') as tar:
    for name in names:tar.add(b/name,arcname=name)
print(out,len(names),out.stat().st_size)
