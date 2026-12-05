"""Actual endpoint schedule for the two pinned RoboTwin shake experts.

The experts alternate two quaternion goals three times. Match those orientations
to recorded poses, then project the recorded endpoint, never an invented action.
"""
import numpy as np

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
  relevant=[s for s in segments if arm in s['arms'] and any(x in s['semantic_phase'] for x in ('shake','shaking'))]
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
  for s in relevant:
   starts=s['start_frame'];schedule=[]
   for kind,at in blocks:
    if at<starts:continue
    stop=min(at,s['end_frame'])
    schedule.append(dict(arm=arm,start_frame=starts,end_frame=stop,native_frame=int(indices[at]),
     coordinate_source='recorded_alternating_shake_endpoint',
     description=f'Next demonstrated shake endpoint {kind+1}; keep holding and use the alternating tilt in the instruction.'))
    starts=stop+1
    if starts>s['end_frame']:break
   if starts<=s['end_frame'] and schedule:schedule[-1]['end_frame']=s['end_frame']
   if schedule:
    s['spatial_targets']=[p for p in s.get('spatial_targets',[]) if p['arm']!=arm]+schedule
    s['operation_points']=[p for p in s.get('operation_points',[]) if not(p['arm']==arm and p.get('semantic_role')=='target')]
    s.setdefault('point_visibility',{}).setdefault(arm,{})['target']=True
  report.append(dict(arm=arm,status='six_recorded_endpoints',canonical_frames=[at for _,at in blocks],angular_threshold_rad=.06))
 label['shake_endpoint_review']=report
 return report
