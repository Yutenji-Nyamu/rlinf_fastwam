"""Read live outcomes, per-task progress and annotation stages without touching jobs."""
import collections,json,os,shutil,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
now=time.time();rows=[]
for p in (D/'natural-rollouts').glob('*/seed-*/done.json'):
 r=json.loads(p.read_text());r['_mtime']=p.stat().st_mtime;rows.append(r)
tasks=sorted(c['name'] for c in json.loads((D/'source_manifest.json').read_text())['sources'])
by=[]
for t in tasks:
 r=[r for r in rows if r['task']==t]
 review=[json.loads(p.read_text()) for p in (D/'target-review-1205'/t).glob('episode_*.json') if p.name.count('.')==1]
 by.append(dict(task=t,recorded=len(r),outcomes=dict(collections.Counter(r['status'] for r in r)),
  v4_review=dict(collections.Counter(r.get('status') for r in review if r.get('version')=='task_goal_v4'))))
windows=[]
for hours in [1,2,3]:
 r=[r for r in rows if now-r.get('time',r['_mtime'])<hours*3600]
 finished=[row for row in r if row['status']=='recovered' or
           (row['status']=='natural_failure' and 'failure' in row and not row.get('recovery_deferred'))]
 windows.append(dict(hours=hours,records=len(r),per_hour=round(len(r)/hours,1),statuses=dict(collections.Counter(r['status'] for r in r)),
                     recovery_cases_closed=len(finished),recovery_cases_saved=sum(row['status']=='recovered' for row in finished)))
roots={}
plate_checks=sorted(p.name for p in D.glob('natural-plate-check-1206*') if p.is_dir())
for name in ['annotations','collected','natural-recovery-examples-1205','natural-success-examples-1205','expert-joint','joint',*plate_checks]:
 p=D/name
 roots[name]=dict(exists=p.exists(),annotations=len(list(p.glob('annotations/*/episode_*.json'))),
  review=sum(json.loads(r.read_text()).get('status')=='reviewed' for r in p.glob('target-review-1205/*/episode_*.json') if r.name.count('.')==1),
  build_complete=(p/'BUILD_COMPLETE.json').exists(),sample_complete=(p/'SAMPLE_COMPLETE.json').exists())
prior=B/'results/progress-generalization-1205.json'
usage=json.loads(prior.read_text()).get('own_usage_gib',{}) if os.environ.get('PROGRESS_SKIP_DU') and prior.exists() else {}
for p in ([] if os.environ.get('PROGRESS_SKIP_DU') else ['/home/chenyiteng','/data/chenyiteng/deployment-20261202/visual-steering56',str(D)]):
 try:
  proc=subprocess.run(['du','-sx','--block-size=1',p],text=True,timeout=45,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  value=proc.stdout.split()[0]
  usage[p]=dict(gib=round(int(value)/2**30,2),partial=proc.returncode!=0)
 except subprocess.TimeoutExpired:usage[p]='scan_timeout'
mounts={p:dict(realpath=os.path.realpath(p),total_gib=round(shutil.disk_usage(p).total/2**30,1),free_gib=round(shutil.disk_usage(p).free/2**30,1)) for p in ['/home','/data','/data2']}
out=dict(time=now,local_time=time.strftime('%Y-%m-%d %H:%M:%S'),tasks=by,windows=windows,roots=roots,own_usage_gib=usage,mounts=mounts,
 remaining_records=3200-len(rows),statuses=dict(collections.Counter(r['status'] for r in rows)))
(B/'results/progress-generalization-1205.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
