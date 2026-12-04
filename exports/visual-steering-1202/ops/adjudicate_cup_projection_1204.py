"""Record the observed out-of-view grasp without inventing a point or changing actions."""
import json,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
geometry=json.loads((B/'results/last-contact-examples-1204.json').read_text())[0]
grasp=next(e for e in geometry['event_projection'] if e['kind']=='grasp')
assert grasp['frame']==74 and grasp['uv'][0]>640
p=D/'annotation-review-1204/place_empty_cup/episode_000004.review.json'
review=json.loads(p.read_text())
decision=dict(time=time.time(),task='place_empty_cup',episode=4,
 decision='retain verified events, pair look-ahead release, and out-of-view projection omission',
 reason='The actual grasp TCP projects to x=671.93 in a 640-wide head image. The original frame shows the cup at the right edge. Native and canonical images match after the original BGR conversion and resize (mean pixel error 0.207/255); frame indices and state/action match. The renderer correctly omits the off-image TCP instead of clipping it onto the border. The future release cross during grasp approach follows the existing paired grasp/release contract; it is not a fabricated release event in that stage.',
 source='RoboTwin c3ddfa8 robot._trans_endpose and camera.get_config; project robotwin50_guidance.select_point_events and project_path',
 adjudicator='controlling Codex session; original image, recorded geometry and source inspected',
 grasp_projection=grasp,review_path=str(p),label_changed=False)
(p.parent/'episode_000004.adjudication.json').write_text(json.dumps(decision,indent=2))
(B/'results/cup-projection-adjudication-1204.json').write_text(json.dumps(decision,indent=2))
print(json.dumps(decision))
