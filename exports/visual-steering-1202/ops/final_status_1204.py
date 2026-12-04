"""Public-safe current receipts; no credentials or other users' process details."""
import collections,csv,json,os,subprocess,time,xml.etree.ElementTree as ET
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
labels=[read(p) for p in (d/'annotations').glob('*/episode_*.json')]
reviews=[read(p) for p in (d/'annotation-review-1204').glob('*/*.review.json')]
done=[read(p) for p in (d/'natural-rollouts').glob('*/seed-*/done.json')]
plan=read(b/'collection-queue.json')
out=dict(time=time.time(),local_time=time.strftime('%Y-%m-%d %H:%M:%S %Z'),
 labels=dict(complete=sum(not x.get('visual_semantics_pending') for x in labels),expected=2500,
             per_task=dict(collections.Counter(x['task'] for x in labels))),
 reviews=dict(completed=len(reviews),changed=sum(x['changed'] for x in reviews),
              initial_selected=len(read(d/'quality-review-selected-1204.json')),
              complete=(d/'QUALITY_REVIEW_COMPLETE.json').exists(),
              recent=[{k:x[k] for k in ['task','episode','changed','findings']} for x in sorted(reviews,key=lambda x:x['time'])[-3:]]),
 collection=dict(completed=len(done),statuses=dict(collections.Counter(x['status'] for x in done)),
                 per_task=dict(collections.Counter(x['task'] for x in done)),
                 latest=sorted(done,key=lambda x:x.get('time',0))[-3:]),
 queue=dict(enabled=plan['enabled'],episodes=len(plan['episodes']),tasks=len({x['task'] for x in plan['episodes']}),
            episodes_per_task=plan['episodes_per_task'],envs_per_gpu=plan['envs_per_gpu'],physical_gpus=plan['physical_gpus']),
 phase=read(b/'slot-11-visual-priority-1204/status.json'),
 online_trial=read(b/'results/natural-recovery-online-1204-progress.json'),
 disk=subprocess.check_output(['df','-h','/data2/chenyiteng'],text=True))
out['gpus']=[dict(index=int(r[0]),used_mib=int(r[1]),total_mib=int(r[2]),utilization=int(r[3])) for r in csv.reader(
 subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines())]
processes={}
for p in Path('/proc').glob('[0-9]*'):
 try:
  if p.stat().st_uid!=os.getuid():continue
  cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  fields=(p/'stat').read_text().rsplit(')',1)[1].split()
  if fields[0]!='Z':processes[int(p.name)]=dict(ppid=int(fields[1]),cmd=cmd)
 except (FileNotFoundError,PermissionError,ProcessLookupError):pass
visual={pid for pid,x in processes.items() if str(b) in x['cmd']}
for _ in range(8):visual|={pid for pid,x in processes.items() if x['ppid'] in visual}
out['active_jobs']=[dict(pid=pid,command=x['cmd']) for pid,x in processes.items()
 if any(n in x['cmd'] for n in ('parallel_natural_collection.py','robotwin50_annotate.py','finish_missing_labels_1204.py','finish_quality_review_1204.py'))]
xml=ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x'],text=True))
out['visual_gpu_contexts']=[]
for index,gpu in enumerate(xml.findall('gpu')):
 for proc in gpu.findall('./processes/process_info'):
  if int(proc.findtext('pid')) in visual:
   out['visual_gpu_contexts'].append(dict(gpu=index,pid=int(proc.findtext('pid')),type=proc.findtext('type'),memory=proc.findtext('used_memory')))
out['outside_assigned_cards']=[x for x in out['visual_gpu_contexts'] if x['gpu'] not in [5,6]]
for gpu in [5,6]:
 p=d/f'natural-rollouts/parallel-runtime/policy-g{gpu}-batches.jsonl'
 rows=[]
 if p.exists():
  for line in p.read_text().splitlines():
   try:rows.append(json.loads(line))
   except json.JSONDecodeError:pass
 out.setdefault('batch_metrics',{})[gpu]=dict(records=len(rows),recent=rows[-2:])
(b/'results/current-delivery-1204.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps(out,ensure_ascii=False))
