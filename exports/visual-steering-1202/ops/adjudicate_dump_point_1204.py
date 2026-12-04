"""Correct a visible left/right description; keep the demonstrated instruction and coordinates."""
import json,time
from pathlib import Path
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
p=d/'annotations/dump_bin_bigbin/episode_000000.json';label=json.loads(p.read_text())
segment=next(s for s in label['segments'] if s['start_frame']==82)
point=segment['operation_points'][0]
assert point['reference_frame']==82 and point['uv_normalized']==[.37,.64]
old=point['description']
point['description']="Visible rim of the small bin's flared opening; orient this opening downward over the receiving bin to pour."
record=dict(time=time.time(),task='dump_bin_bigbin',episode=0,field='operation_points[0].description',
 before=old,after=point['description'],reason='Main-window inspection of actual frame 82: point is on the image-left visible rim. Remove unsupported right-hand wording; pixel and instruction unchanged.')
out=d/'annotation-review-1204/dump_bin_bigbin';out.mkdir(exist_ok=True)
(out/'episode_000000.main-adjudication.json').write_text(json.dumps(record,indent=2))
p.write_text(json.dumps(label,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(record))
