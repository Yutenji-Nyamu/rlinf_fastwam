"""Refresh only this experiment and annotation retry receipts."""
import collections,json,time,subprocess,os
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
r=Path.home()/'results/bottle-time256-fp32-56/bottles-stage-grpo/checkpoints'
out=dict(time=time.time(),labels=sum(1 for _ in (d/'annotations').glob('*/episode_*.json')),retry={})
for name in ['transport','semantic']:
    log=d/f'annotation-{name}-retry-1204.log'
    rows=[json.loads(s) for s in log.read_text().splitlines() if s.startswith('{')] if log.exists() else []
    launch=json.loads((d/f'annotation-{name}-retry-1204-launch.json').read_text())
    out['retry'][name]=dict(pid=launch['pid'],process_exists=Path(f'/proc/{launch["pid"]}').exists(),
        completed=sum(v.get('status')=='labeled' and not v.get('visual_pending') for v in rows),
        errors=dict(collections.Counter(v.get('error') for v in rows if v.get('status')=='error')),last=rows[-3:])
out['checkpoints']=[json.loads(p.read_text()) for p in r.glob('*/dojo-complete.json')]
out['gpu56']=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
out['free_data2_gib']=os.statvfs('/data2').f_bavail*os.statvfs('/data2').f_frsize/2**30
out['live_collection_episodes']=len(json.loads((b/'collection-queue.json').read_text())['episodes'])
out['candidate_collection_episodes']=len(json.loads((b/'collection-queue-50-candidate.json').read_text())['episodes'])
(b/'results/review-status-1204.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(out,ensure_ascii=False))
