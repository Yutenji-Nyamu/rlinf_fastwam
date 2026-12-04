"""Run the user's visual-language data and single SFT before returning to GRPO."""
import json,runpy,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
root=b/'slot-11-visual-priority-1204'
def status(phase,**fields):
    row=dict(time=time.time(),phase=phase,**fields)
    tmp=root/'status.next';tmp.write_text(json.dumps(row,indent=2));tmp.replace(root/'status.json')
    print(json.dumps(row),flush=True)
status('VISUAL_PRIORITY_STARTED')
runpy.run_path(str(b/'ops/formal_before_expo.py'))['run_before_expo'](
    Path.home()/'deployment-20261128/fastwam-expo56',status_callback=status)
status('VISUAL_DATA_AND_SFT_COMPLETE')
