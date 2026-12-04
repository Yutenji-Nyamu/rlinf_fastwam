from pathlib import Path
import tarfile
B=Path(__file__).resolve().parents[1]
names=['data/point_semantics.py','data/robotwin50_pipeline.py','data/robotwin50_annotate.py',
 'data/robotwin50_language.py','inference/visual_guidance.py','inference/test_two_point_semantics.py',
 'ops/migrate_two_point_semantics_1204.py']
with tarfile.open(B/'private/semantics-v2.tar','w') as t:
 for n in names:t.add(B/n,arcname=n)
print(len(names))
