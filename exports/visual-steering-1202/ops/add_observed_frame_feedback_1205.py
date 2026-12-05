"""Record concrete second-look failures before their queued overlay review."""
import json,time
from pathlib import Path
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
cases=[
 ('click_alarmclock',16,'Actual generated f0/f69 cross uses TCP [80,61] above the top-left clock corner, floating off the visible top button. Choose the actual visible button/contact surface, not an elevated wrist endpoint.'),
 ('move_stapler_pad',23,'Actual generated f0 source [406,217] floats above the white stapler. Select its visible graspable body part; the mat target is correct.'),
 ('turn_switch',24,'Actual generated f65/f121 target [604,182] lies below/right of the white switch plate; visible panel/button is around [584,148]. Use the actual switch contact part, not a hand endpoint. Reconfirm on raw images.'),
 ('put_object_cabinet',32,'Actual generated f91 right source [300,155] falls below the visible silver handle at y135-139. Select the actual handle contact part from the raw frame; keep correct later drawer-interior target and completion cleanup.'),
 ('place_bread_skillet',30,'Generated f171 cross [128,325] is on empty table while pan center is around [389,244]. The position+place phase is merged; do not retain frame0 receiver pose after pan moves. Stage refinement will supply the actual supporting-arm stop boundary.'),
 ('place_bread_skillet',33,'Generated f151 cross [507,279] is beside the hand while pan center is around [335,268]. The position+place phase is merged; do not retain pre-movement frame57 receiver pose. Stage refinement will supply the actual supporting-arm stop boundary.')]
for task,ep,feedback in cases:
 p=D/'target-review-1205'/task/f'episode_{ep:06d}.json';r=json.loads(p.read_text())
 backup=p.with_suffix('.before-second-visual-audit.json')
 if not backup.exists():backup.write_text(json.dumps(r,ensure_ascii=False,indent=2))
 r.update(status='needs_frames',attempt=0,human_review_feedback=feedback)
 p.write_text(json.dumps(r,ensure_ascii=False,indent=2))
 label=D/'annotations'/task/p.name;a=json.loads(label.read_text());a['target_review_pending']=feedback
 tmp=label.with_suffix('.next');tmp.write_text(json.dumps(a,ensure_ascii=False,indent=2));tmp.replace(label)
(D/'second-visual-feedback-1205.json').write_text(json.dumps(dict(time=time.time(),cases=cases),ensure_ascii=False,indent=2))
print(json.dumps(dict(cases=len(cases))))
