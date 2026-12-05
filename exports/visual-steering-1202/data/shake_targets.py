"""Actual endpoint schedule for the two pinned RoboTwin shake experts.

The experts alternate two quaternion goals three times. Match those orientations
to recorded poses, then project the recorded endpoint, never an invented action.
"""
import re

import numpy as np


def is_shake_phase(phase):
 """Select actual shaking, not orientation/preparation for a later shake."""
 words=re.findall(r'[a-z]+',phase.lower())
 shake_at=next((i for i,word in enumerate(words) if word in ('shake','shaking')),None)
 if shake_at is None:return False
 if any(word in words for word in ('prepare','preparing','preparation','ready')):return False
 if any(word in words[:shake_at] for word in ('for','before','pre','to')):return False
 return True


def canonical_edge_direction(value):
 """Normalize direction words without inventing a more precise image edge."""
 if not isinstance(value,str):return ''
 compact=re.sub(r'[\s_-]+','',value.strip().lower())
 vertical={'top':('top','upper','up','above','north'),
           'bottom':('bottom','lower','down','below','south')}
 horizontal={'left':('left','west'),'right':('right','east')}
 names={alias:edge for edge,aliases in {**vertical,**horizontal}.items() for alias in aliases}
 for v,va in vertical.items():
  for h,ha in horizontal.items():
   for a in va:
    for b in ha:names[a+b]=names[b+a]=v+'-'+h
 return names.get(compact,'')


def offscreen_bearing_agrees(review_direction,bearing_direction):
 """A direction-only object goal may name a coarser region than its TCP bearing.

 'Top right' and 'top' share the top edge without a contradictory component.
 This accepts their coarse direction agreement; it never moves or replaces UV.
 """
 reviewed=canonical_edge_direction(review_direction)
 bearing=canonical_edge_direction(bearing_direction)
 if not reviewed or not bearing:return False
 a,b=set(reviewed.split('-')),set(bearing.split('-'))
 if not a.intersection(b):return False
 combined=a|b
 return not ({'top','bottom'}<=combined or {'left','right'}<=combined)

def quatmul(a,b):
 w,x,y,z=a;v,i,j,k=b
 return np.array([w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v])

def expert_targets(task):
 q=np.array([1,0,0,1],float)/np.sqrt(2)
 if task=='shake_bottle_horizontally':
  r=quatmul([np.cos(np.pi/4),0,np.sin(np.pi/4),0],q);q=np.array([-r[1],r[0],r[3],-r[2]])
 result=[]
 for sign in (1,-1):
  r=quatmul([np.cos(sign*7*np.pi/16),0,np.sin(sign*7*np.pi/16),0],q)
  result.append(np.array([-r[1],r[0],r[3],-r[2]]))
 return result

def add_shake_targets(label,native):
 if label['task'] not in ('shake_bottle','shake_bottle_horizontally'):return []
 goals=expert_targets(label['task']);segments=label['segments'];indices=native['indices'];report=[]
 for arm in sorted({a for s in segments for a in s['arms']}):
  relevant=[s for s in segments if arm in s['arms'] and is_shake_phase(s['semantic_phase'])]
  if not relevant:continue
  poses=native['arms'][arm]['tcp'][indices];q=poses[:,3:];q=q/np.linalg.norm(q,axis=1,keepdims=True)
  start=min(s['start_frame'] for s in relevant)
  distance=np.column_stack([2*np.arccos(np.clip(np.abs(q@g),0,1)) for g in goals])
  matched=np.where(distance.min(1)<.06,distance.argmin(1),-1);matched[:start]=-1
  blocks=[];i=start
  while i<len(matched):
   if matched[i]<0:i+=1;continue
   kind=int(matched[i]);j=i+1
   while j<len(matched) and matched[j]==kind:j+=1
   if j-i>=2:
    at=i+int(np.argmin(distance[i:j,kind]))
    if blocks and blocks[-1][0]==kind:
     blocks[-1]=(kind,at)
    else:blocks.append((kind,at))
   i=j
  # A coarse orientation+shake phase may include an earlier passage through
  # the first orientation. The expert's final six alternating arrivals are
  # the three explicit cycles, followed by a distinct restored orientation.
  if len(blocks)>6:blocks=blocks[-6:]
  if [k for k,_ in blocks]!=[0,1,0,1,0,1]:
   report.append(dict(arm=arm,status='needs_endpoint_review',matches=blocks));continue
  missing_restore_goal=False
  for s in relevant:
   original_targets=[p for p in s.get('spatial_targets',[]) if p['arm']==arm]
   starts=s['start_frame'];schedule=[]
   for kind,at in blocks:
    if at<starts:continue
    stop=min(at,s['end_frame'])
    schedule.append(dict(arm=arm,start_frame=starts,end_frame=stop,native_frame=int(indices[at]),
     coordinate_source='recorded_alternating_shake_endpoint',
     description=f'Next demonstrated shake endpoint {kind+1}; keep holding and use the alternating tilt in the instruction.'))
    starts=stop+1
    if starts>s['end_frame']:break
   if starts<=s['end_frame'] and schedule:
    restores=any(word in s['semantic_phase'].lower() for word in ('restore','return'))
    if restores:
     # A merged shake+restore label has a new high-level goal after cycle 3.
     # Reuse that reviewed future goal; the past sixth arrival is not the
     # restored orientation and must not remain the target through this tail.
     last_arrival=int(indices[blocks[-1][1]])
     stage_end=int(indices[s['end_frame']])
     future=[p for p in original_targets if
      last_arrival<int(p['native_frame'])<=stage_end and
      p.get('coordinate_source')!='recorded_alternating_shake_endpoint']
     if future:
      restored=dict(min(future,key=lambda p:int(p['native_frame'])))
      restored.update(start_frame=starts,end_frame=s['end_frame'])
      schedule.append(restored)
     else:
      missing_restore_goal=True
    else:
     schedule[-1]['end_frame']=s['end_frame']
   if schedule:
    s['spatial_targets']=[p for p in s.get('spatial_targets',[]) if p['arm']!=arm]+schedule
    s['operation_points']=[p for p in s.get('operation_points',[]) if not(p['arm']==arm and p.get('semantic_role')=='target')]
    s.setdefault('point_visibility',{}).setdefault(arm,{})['target']=True
  row=dict(arm=arm,status='needs_endpoint_review' if missing_restore_goal else 'six_recorded_endpoints',
   canonical_frames=[at for _,at in blocks],angular_threshold_rad=.06)
  if missing_restore_goal:row['reason']='Mixed shake/restore stage needs its reviewed future restored-pose target.'
  report.append(row)
 label['shake_endpoint_review']=report
 return report
