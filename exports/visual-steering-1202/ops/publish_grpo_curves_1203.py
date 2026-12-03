"""Publish the same curve files using the existing fixed-account server SSH key."""
import json,os,subprocess,tarfile
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');repo=b/'rlinf'
branch='codex/dojo-bottle-stage-grpo-20261129'
prefix='experiments/dojo-bottle-stage-grpo/process-scaling/dec01/time-study/'
data=json.loads((b/'results/grpo-curve-1203.json').read_text())
svg=(b/'results/grpo-success-1203.svg').read_text()
assert 'Yutenji-Nyamu/rlinf_fastwam' in subprocess.check_output(['git','remote','get-url','publication'],cwd=repo,text=True)
env=dict(os.environ,GIT_INDEX_FILE=str(b/f'results/grpo-publish-index-{data["completed"]}'))
def git(*args,input=None):
 p=subprocess.run(['git',*args],cwd=repo,env=env,input=input,text=True,capture_output=True)
 if p.returncode:raise RuntimeError(p.stderr[-2200:])
 return p.stdout.strip()
git('fetch','publication',branch)
head=git('rev-parse','FETCH_HEAD')
readme=git('show',head+':'+prefix+'README.md')
ev=data['eval'];best=max(ev,key=lambda v:v['won']);last=ev[-1]
start,end='<!-- current-training-curve -->','<!-- /current-training-curve -->'
rows=['| 轮次 | 固定独评 | 官方前25局 | 平均瓶数 |','|---:|---:|---:|---:|']
rows += [f'| {v["round"]} | {v["won"]}/32 | {v["official25"]}/25 | {v["mean_bottles"]:.2f} |' for v in ev]
block='\n\n'.join([start,'## 训练和独立评估',f'更新至第{data["completed"]}轮。第{best["round"]}轮最高{best["won"]}/32，最新第{last["round"]}轮为{last["won"]}/32。',
 '![训练、5轮滑动平均及固定布局独评](success.svg)','\n'.join(rows),'[逐轮训练、固定布局独评与同任务历史数据](curve-data.json)',end])
assert start in readme and end in readme
readme=readme.split(start,1)[0]+block+readme.split(end,1)[1]
files={'README.md':readme+'\n','success.svg':svg,'curve-data.json':json.dumps(data,indent=2,ensure_ascii=False)+'\n'}
full_files={prefix+name:content for name,content in files.items()}
diagnostic=b/'results/grpo-diagnosis-1203.tar.gz'
if diagnostic.is_file():
 allowed={'dec03/README.md','dec03/RESEARCH_CAVEATS.md','dec03/precision-evidence.json',
          'dec03/stage-analysis.json','dec03/precision_audit.py','dec03/analyze_stages.py',
          'dec02/interpret_stages.py','dec02/stage-review-1202.md'}
 with tarfile.open(diagnostic) as tf:
  for member in tf:
   assert member.isfile() and member.name in allowed
   content=tf.extractfile(member).read().decode('utf-8-sig')
   full_files['experiments/dojo-bottle-stage-grpo/process-scaling/'+member.name]=content
 link='[12月3日：更新精度、历史复盘与256→512](../../dec03/README.md)'
 full_files[prefix+'README.md']=full_files[prefix+'README.md'].replace(end,link+'\n\n'+end,1)

git('read-tree',head)
for name,content in full_files.items():
 content='\n'.join(line.rstrip() for line in content.splitlines())+'\n'
 blob=git('hash-object','-w','--stdin',input=content)
 git('update-index','--add','--cacheinfo','100644',blob,name)
git('diff','--cached','--check',head)
changed=git('diff','--cached','--name-only',head).splitlines()
assert set(changed)<=set(full_files)

tree=git('write-tree')
commit=git('commit-tree',tree,'-p',head,'-m',f'Refresh bottle GRPO curves through round {data["completed"]}') if tree!=git('rev-parse',head+'^{tree}') else head
git('push','publication',commit+':refs/heads/'+branch)
assert git('ls-remote','publication','refs/heads/'+branch).split()[0]==commit
assert json.loads(git('show',commit+':'+prefix+'curve-data.json'))['completed']==data['completed']
result=dict(round=data['completed'],commit=commit,url=f'https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/{commit}/{prefix}README.md')
(b/'results/published-grpo-curves-1203.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
