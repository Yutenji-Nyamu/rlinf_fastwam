import json,time
from pathlib import Path
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
p=d/'annotation-review-1204/adjust_bottle/episode_000000.review.json'
review=json.loads(p.read_text());assert review['changed'] is False
decision=dict(time=time.time(),task='adjust_bottle',episode=0,review_response=str(p),
 decision='retain existing label and fixed grasp point',
 reason='The automatic review called the retained original grasp point a rendering defect. This is a false positive: the accepted GR00T2-style contract retains event coordinates through grasp/transport. Only future-frame operation-point mismatch at step start is the targeted defect.',
 evidence=['robotwin50_guidance.select_point_events','04_BASELINE_AND_ENGINEERING_TREE.md fixed grasp/release convention'],
 adjudicator='controlling Codex session; source and contract review')
(p.parent/'episode_000000.adjudication.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision))
