from pathlib import Path
import tarfile
B=Path(__file__).resolve().parents[1]
names=['ops/terminal_grpo_queue_1204.py','ops/check_terminal_recipe_1204.py',
 'ops/after_visual_sft_1204.py','ops/formal_before_expo.py','training/launch_sft.sh',
 'inference/parallel_natural_collection.py','inference/natural_failure_pipeline.py']
with tarfile.open(B/'private/after-visual-1204.tar','w') as tar:
 for n in names:
  data=(B/n).read_bytes()
  if n.endswith('.py'):compile(data,n,'exec')
  tar.add(B/n,arcname=n)
print(len(names))
