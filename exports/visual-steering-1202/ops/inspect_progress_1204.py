"""Compact read-only annotation and GRPO inspection."""
import collections,json,subprocess,time
from pathlib import Path
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
r=Path.home()/'deployment-20261203/bottle-time256-fp32-56'
def lines(p):return [json.loads(v) for v in p.read_text().splitlines() if v.startswith('{')] if p.exists() else []
labels=list((d/'annotations').glob('*/episode_*.json'))
rows=lines(d/'annotation-all.log');errors=[v for v in rows if v.get('status')=='error']
out=dict(time=time.time(),labels=len(labels),errors=dict(collections.Counter(v['error'] for v in errors)),
         error_tasks=dict(collections.Counter(v['task'] for v in errors)),
         evaluations=lines(r/'evaluations.jsonl'),
         annotation_processes=subprocess.check_output(['pgrep','-afu',str(__import__('os').getuid()),'robotwin50_annotate.py'],text=True) if subprocess.call(['pgrep','-fu',str(__import__('os').getuid()),'robotwin50_annotate.py'],stdout=subprocess.DEVNULL)==0 else '')
out['logs']=[str(p) for p in r.rglob('*') if p.is_file() and p.suffix in ('.jsonl','.log') and len(p.relative_to(r).parts)<=2]
out['unresolved_examples']=[]
for task in ['shake_bottle','shake_bottle_horizontally','dump_bin_bigbin']:
    ps=sorted((d/'annotation-responses'/task).glob('episode_000000.turn*.json'))
    out['unresolved_examples'].append(dict(task=task,responses=[json.loads(p.read_text()) for p in ps]))
print(json.dumps(out,ensure_ascii=False))
