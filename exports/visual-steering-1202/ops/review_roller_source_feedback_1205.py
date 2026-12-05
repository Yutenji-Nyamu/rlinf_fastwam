"""Return an actually observed TCP-versus-object mismatch to the reviewer."""
import json
from pathlib import Path
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-recovery-examples-1205')
p=D/'target-review-1205/grab_roller/episode_000000.json'
r=json.loads(p.read_text());backup=p.with_suffix('.before-source-feedback.json')
if not backup.exists():backup.write_text(json.dumps(r,ensure_ascii=False,indent=2))
feedback='Actual generated images: right source at f0/f32 projects 15-25 pixels above the visible wooden roller; left source at f733 also floats above the left handle. These are recorded grasp TCP proxies, not the visible grasp parts. Choose each real handle part from the raw frame, using image/sim_point. Preserve correct stages and consumed-source cleanup.'
r.update(status='needs_frames',attempt=0,human_review_feedback=feedback)
p.write_text(json.dumps(r,ensure_ascii=False,indent=2))
label=D/'annotations/grab_roller/episode_000000.json';a=json.loads(label.read_text());a['target_review_pending']=feedback
tmp=label.with_suffix('.next');tmp.write_text(json.dumps(a,ensure_ascii=False,indent=2));tmp.replace(label)
print(json.dumps(dict(task='grab_roller',episode=0,feedback=feedback)))
