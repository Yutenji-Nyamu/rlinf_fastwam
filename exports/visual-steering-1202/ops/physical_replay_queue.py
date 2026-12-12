import sys,os,time,subprocess,json,concurrent.futures
from pathlib import Path
from cabinet_experiment import SCREEN,B,LANG,read
from size_runtime import AP,environment
root=B/'size-ranking-1207/physical-replay'
root.mkdir(exist_ok=True)
kind=sys.argv[1]
n=int(sys.argv[2])
if kind=='drawer':
 ids=[x['episode'] for x in read(LANG) if read(SCREEN/f"{x['seed']}.json")['status']=='passed']
else:
 ids=[x['seed']for x in read(B/'public/sorting-contact-1212.json')if not x['win'] and x["other"] and x['raised']<3]
print(kind,len(ids),flush=True)
def run(i):
 for j in ids[i::n]:
  target=root/f'{kind}-{j}.npz'
  if target.exists():continue
  args=[AP,'-Bu',str(B/'ops/physical_replay.py')]+(['drawer'] if kind=='drawer' else [])+[str(j)]
  with (root/f'{kind}-{j}-single.log').open('ab')as log:
   proc=subprocess.run(args,cwd=B/'rpent',env=environment(5+i%2),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
  print(kind,j,proc.returncode,target.is_file(),flush=True)
  if proc.returncode and not target.exists():break
with concurrent.futures.ThreadPoolExecutor(n)as pool:list(pool.map(run,range(n)))
print('saved',len(list(root.glob(kind+'-*.npz'))),flush=True)
