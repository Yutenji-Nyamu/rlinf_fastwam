"""Read-only failure diagnostics. The native score is always read from result.json.
Optional first argument is the old cabinet_slots.py to compare against. No images
or per-action contacts are exported. This entry point runs in the project runtime.
"""
import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from size_runtime import B,EVALUATION as ev
q=B/'size-ranking-1207'
bank=B/'public/cabinet-train-origin192-v1.json'
sys.path.insert(0,str(B/'inference'))
import cabinet_slots as new
from cabinet_experiment import read

def compare(old,new,bank,ev,w,variant):
 root=ev/f"cabinet-{variant}-cabinet-train-origin192-v1/formal/A"
 folder=w if variant=='base' else w/variant
 stats=Counter()
 fail=[]
 for key in bank['seeds']:
  src=root/f"seed-{key}"
  assert (folder/f'{key}.npz').is_file()
  with np.load(folder/f'{key}.npz') as ds:
   assert np.max(ds['error'])==0
   contacts=ds['mask'][:,[0,1],[0,1]]
  with np.load(src/'scorer.npz')as data:m=data['step_xyz_tcp_grip_qpos']
  init=read(src/'initial.json');sc=read(src/'result.json')
  origin=np.array(init['xyz'][1]);offset=np.array(init['handle_relative'])
  assert len(m)==len(contacts)==sc["steps"] and bank["by_seed"][str(key)]["episode_info"]["{a}"]=="left"
  stats['steps']+=len(m)
  stats['episodes']+=1
  win=bool(sc['native_success'])
  stats['wins']+=int(win)
  results=[]
  for version in (old,new):
   route=version.Drawer('left')
   for row,bits in zip(m,contacts):
    version.advance_world(route,int(row[0]),(row[1:4],row[4:7]),origin,row[13],row[14],row[7:10],row[10:13],offset,bits)
   results.append(route)
  before,after=results
  for label,route in zip(('old','new'),results):
   placed=next((e['step'] for e in route.events if e.get("active")=="place"),None)
   if win:
    stats[label+'_ever_place']+=int(placed is not None)
    stats[label+'_before_success']+=int(placed is not None and placed<len(m))
    stats[label+'_finish_place']+=int(route.active=='place')
   else:
    stats[label+'_failed_place']+=int(placed is not None)
  if win and after.active!='place':fail.append(key)
  if before.events!=after.events:stats['changed_success' if win else 'changed_failure']+=1
  for e in after.events:
   if e.get('active')=='place':
    travel=origin[1]-m[e['step']-1,5]
    assert travel>=new.OPEN_TRAVEL_M
    stats['entries']+=1
 return dict(stats=stats,pending=fail)

def diagnose(poses,origin,mask):
 item,door=poses[:,1:4],poses[:,4:7]
 travel=(origin[1,1]-door[:,1])*1e3
 lift=(item[:,2]-origin[0,2])*1e3
 grip=poses[:,13]
 shut=grip<=.5
 pinch=shut&(mask[:,0,0]==3)
 raised=np.zeros(len(poses),bool)
 start=None
 for t in range(len(poses)):
  if not shut[t]:start=None
  elif start is None:start=t
  if start is not None and pinch[t] and lift[t]-lift[start]>25:raised[t]=True
 xy=(item[:,:2]-door[:,:2])*1e3
 inside=(np.abs(xy)<50).all(1)&(lift>7)&(lift<120)
 if not pinch.any():cause='no_pinch'
 elif not raised.any():cause='no_carry'
 elif travel.max()<125:cause='no_pull'
 elif any(travel[np.argmax(travel):]<75):cause='reclose'
 elif inside.any():cause='release'
 elif lift[-1]<-100:cause='fall'
 else:cause='offset'
 return (cause,round(float(travel.max()),1),int(raised.sum()),int(inside.sum()),int(lift[-1]),int(np.max(np.abs(xy[-1]))))

if __name__=='__main__':
 old=new
 if len(sys.argv)>1:
  import importlib.util
  spec=importlib.util.spec_from_file_location("prior",sys.argv[1])
  old=importlib.util.module_from_spec(spec)
  spec.loader.exec_module(old)
 w=q/'cabinet-cpu45'
 for tag in ('base','slot1-final'):
  folder=w if tag=='base'else w/tag
  tr=ev/f'cabinet-{tag}-cabinet-train-origin192-v1/formal/A'
  groups=Counter()
  for k in read(bank)['seeds']:
   fp=tr/f'seed-{k}'
   if read(fp/'result.json')['native_success']:continue
   with np.load(fp/'scorer.npz')as data:m=data['step_xyz_tcp_grip_qpos']
   with np.load(folder/f'{k}.npz')as f:mask=f['mask']
   result=diagnose(m,np.asarray(read(fp/'initial.json')['xyz']),mask)
   groups[result[0]]+=1
   print(tag,k,*result)
  print(tag,groups,compare(old,new,read(bank),ev,w,tag))
