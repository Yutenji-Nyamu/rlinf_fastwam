"""Review every active arm's source/target from real frames and pinned expert code."""
from __future__ import annotations
import argparse,concurrent.futures,copy,hashlib,io,json,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE/'inference'),str(BASE/'data')]
from model_budget import probe_config
from rpent.planner.codex import run_probe_turn
from robotwin50_pipeline import episode_data
from build_visual_pair import prepare_source,decode_image,HEAD
from robotwin50_language import validate_labels

VERSION='stage_source_target_v3'
def obj(properties):
 return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)
S={'type':'string'};I={'type':'integer'};UV=dict(type='array',items={'type':'number'},minItems=2,maxItems=2)
ARM=obj(dict(arm=dict(type='string',enum=['left','right']),
 source_mode=dict(type='string',enum=['recorded_grasp','image','sim_point','none']),source_frame=I,source_uv=UV,source_point_id=S,source_description=S,
 target_mode=dict(type='string',enum=['surface','demonstrated_tcp','sim_point','none']),target_frame=I,target_uv=UV,target_point_id=S,target_description=S))
STEP=obj(dict(segment=I,arms=dict(type='array',items=ARM),instruction=S,unresolved=dict(type='boolean'),note=S))
SCHEMA=obj(dict(segments=dict(type='array',items=STEP),notes=S))

def prompt_for(config,prompts,segments,frames,source):
 simple=[dict(index=i,instruction=s['instruction'],phase=s['semantic_phase'],arms=s['arms'],
  start=s['start_frame'],end=s['end_frame'],verified_events=s.get('verified_events',[])) for i,s in enumerate(segments)]
 return f'''Review visual-language point labels for this actual successful robot demonstration.
Each attached image is ONE raw head-camera frame, without any caption, crop or border. The ordered frame
numbers appear below the code. Normalized uv is measured over that complete image. Use three decimal digits.
Return every segment once and every acting/supporting arm once. Preserve boundaries and recorded actions.
Keep correct instructions; correct wrong objects, arms, destinations, holding/release relations or orientation
using these frames and the expert code. No long reasoning.

ONLY two forms: source disc = manipulated object/grasp/contact part; target cross = current step's destination
or interaction target, not necessarily release. Arm color is independent of semantic role.
For each arm explicitly choose source and target. Unused frame=-1 and uv=[0,0].
When recorded simulator point candidates are supplied, prefer mode=sim_point with the exact point_id and
reference frame for the intended object part/receiving surface. The program uses its measured 3D position;
do not estimate its pixels. Use empty point_id for all other modes. A candidate is valid only for its recorded
frame; select the frame matching the intended current-stage pose, especially for moving receivers.
SOURCE: recorded_grasp uses the actual verified grasp, including last grasp while still holding. Held scanner,
hammer, skillet, basket, bottle or transfer donor still needs its source. image uses a clearly visible operated
part if no grasp event represents it; source_frame must be supplied; source_uv normalized within that raw image.
none means released/finished or no object/contact relevant; never mark empty space as an object.
For direct pressing with an empty gripper, source=none plus a verified contact target cross is complete;
do not mark unresolved solely because there is no held source object. For scanning, the actual receiving
box face is the interaction target; a readable printed barcode is not required by the native task.
TARGET:
- surface: actual receiving surface/opening/action target: pad/coaster/plate/bowl center, basket interior,
  scale platform, rack support, mug peg engagement, drawer interior, stamp/block contact, barcode face,
  skillet interior. NOT wrist/TCP above it, basket handle, rack base or blank area. Earlier visible reference
  works for static targets occluded later. A moving skillet/basket needs its intended stage pose reference.
- demonstrated_tcp: actual arm TCP at target_frame (canonical frame). Use for free-space lift, presentation,
  aerial handover, lid/door/drawer opening, held rotation or out-of-view goals. Choose the intended motion
  endpoint BEFORE withdrawal, never an unrelated later home pose. Geometry preserves out-of-view direction.
  target_uv=[0,0] is REQUIRED and UNUSED for this mode: the program projects the recorded 3D TCP itself.
  An offscreen/occluded TCP is therefore NOT unresolved when its intended endpoint frame is known from
  the actual motion and code. For an occluded button/contact target, the demonstrated press endpoint can
  also supply its measured contact location; choose the contact frame before retraction.
- none: idle/retreat, waiting support, or initial grasp before another arm creates the receiving surface.
  Do not carry a future release target through unrelated steps.
For an ordinary grasp-and-place cycle with an already defined destination, show BOTH source and destination
already in the grasp-approach segment, retaining the same destination during transport. Do not remove a
valid next target just because the phase name says grasp. The same applies to an already known lifting or
opening goal. Only defer a destination whose meaning/pose depends on a different intervening step.

Check: handover has donor source/aerial target, receiver grasp, donor release, receiver final goal; the bin
task can have several transfers. Drawer has object grasp, opposite handle grasp, pull-open target, then object
inside the OPEN drawer; a closed handle is never the object's destination. Laptop/microwave require contact
source AND aerial opening endpoint, with actual release/regrasp stages preserved. Skillet/scanner require both
objects represented; skillet/box presentation has an aerial goal before food/scanner acts on interior/barcode.
Basket tasks have receiving opening, subsequent handle grasp, then lifted basket endpoint. Shake has source
plus airborne goal and explicit alternating/rotation language; geometry later gives sequential endpoints,
not unordered extra crosses. A 2D point alone is not an orientation. For offscreen targets use demonstrated
geometry; never invent a visible object at the edge. Verify the claimed part really appears in the chosen
frame. Required ambiguous surfaces/parts set unresolved=true rather than fabricated coordinates.

Pinned expert code (match actual branch and sequence):
{source}
Task: {config['name']}; original task: {prompts[0]}
Current inclusive canonical phases: {json.dumps(simple)}
Observed canonical frames: {frames}
'''

def review(config,ep,root,model=None):
 out=root/'target-review-1205'/config['name']/f'episode_{ep:06d}.json'
 labelpath=root/'annotations'/config['name']/f'episode_{ep:06d}.json'
 label=json.loads(labelpath.read_text());old=copy.deepcopy(label)
 previous=json.loads(out.read_text()) if out.exists() else None
 if previous and previous.get('status')=='reviewed' and label.get('visual_review_version')!=VERSION:previous=None
 if previous and previous.get('version')==VERSION and (previous['status']=='reviewed' or previous.get('attempt',1)>=2):return previous
 if previous and previous.get('version')!=VERSION:previous=None
 source=prepare_source(config);_,table,_,_,native,prompts=episode_data(config,source,ep)
 segments=label['segments'];frames=sorted({0,len(prompts)-1,*[f for s in segments for f in
  (s['start_frame'],(s['start_frame']+s['end_frame'])//2,s['end_frame'])]})
 if previous:
  for d in previous.get('response',{}).get('segments',[]):
   if d['unresolved']:
    s=segments[d['segment']];frames+=np.linspace(s['start_frame'],s['end_frame'],7,dtype=int).tolist()
  frames=sorted(set(frames))
 images=[]
 for f in frames:
  rgb=decode_image(table[HEAD][f].as_py(),source['root'])
  buf=io.BytesIO();Image.fromarray(rgb).save(buf,format='PNG');images.append(buf.getvalue())
 codepath=Path(config['source_code']) if config.get('source_code') else BASE/'robotwin-source-cache/envs'/f"{config['name']}.py"
 prompt=prompt_for(config,prompts,segments,frames,codepath.read_text())
 candidates={}
 for f in frames:
  if f>=len(native.get('scene_points',[])):continue
  for name,actor in native['scene_points'][f].items():
   for key,pose in actor.get('points',{}).items():
    candidates.setdefault(f,{})[name+'/'+key]=pose[:3]
 if candidates:prompt+='\nRecorded simulator point candidates (frame -> point_id -> world xyz): '+json.dumps(candidates)
 if previous:
  # Wrist views help identify occluded objects and contacts, while all image
  # coordinates remain in the head camera. Only uncertain stages need extras.
  wrist_frames=sorted({f for d in previous.get('response',{}).get('segments',[]) if d['unresolved']
   for s in [segments[d['segment']]] for f in (s['start_frame'],(s['start_frame']+s['end_frame'])//2,s['end_frame'])})
  views=[]
  for f in wrist_frames:
   for camera in ('cam_left_wrist','cam_right_wrist'):
    rgb=decode_image(table['observation.images.'+camera][f].as_py(),source['root'])
    buf=io.BytesIO();Image.fromarray(rgb).save(buf,format='PNG');images.append(buf.getvalue());views.append([f,camera])
  if views:prompt+='\nAfter the head images, these raw wrist images are supplied for object/contact verification: '+json.dumps(views)+'. Never return wrist coordinates as head uv. Use recorded geometry for a head-occluded goal when its contact/motion endpoint is verified.'
 request=root/'requests'/config['name']/f'episode_{ep:06d}.json'
 if request.exists():
  execution=json.loads(request.read_text()).get('execution_context')
  if execution:prompt+='\nACTUAL COLLECTED EXECUTION: follow recorded tool spans and observed frames. Program source can contain later planned calls that never ran after native success; never describe them as executed motion. '+json.dumps(execution)
 if previous:prompt+='\nPrior unresolved observations: '+previous.get('response',{}).get('notes',previous.get('error',''))
 cfg,selected=probe_config('review' if previous else 'point_review',model=model);start=time.time()
 response=json.loads(run_probe_turn(cfg,prompt=prompt,model=selected['model'],timeout_s=300,image_bytes=images,output_schema=SCHEMA))
 out.parent.mkdir(parents=True,exist_ok=True)
 attempt=2 if previous else 1
 out.with_suffix(f'.attempt-{attempt}.json').write_text(json.dumps(dict(model=selected,response=response,evidence_frames=frames),ensure_ascii=False,indent=2))
 assert sorted(d['segment'] for d in response['segments'])==list(range(len(segments)))
 all_events={arm:sorted({(int(e['native_frame']),e['kind']) for s in segments for e in s.get('verified_events',[]) if e['arm']==arm}) for arm in ('left','right')}
 for d in response['segments']:
  s=segments[d['segment']];assert len({a['arm'] for a in d['arms']})==len(d['arms'])
  s['instruction']=d['instruction'];s['arms']=[a['arm'] for a in d['arms']]
  s['operation_points']=[];s['spatial_targets']=[];s['point_visibility']={}
  for a in d['arms']:
   arm=a['arm'];s['point_visibility'][arm]=dict(source=a['source_mode']!='none',target=a['target_mode']!='none')
   if a['source_mode']=='recorded_grasp':
    at=int(native['indices'][s['start_frame']]);end=int(native['indices'][s['end_frame']])
    history=[e for e in all_events[arm] if e[0]<=at]
    grasp=history[-1] if history and history[-1][1]=='grasp' else next((e for e in all_events[arm] if at<=e[0]<=end and e[1]=='grasp'),None)
    if grasp is None:d['unresolved']=True;d['note']+=' No verified grasp for requested recorded source.'
    else:
     event=dict(arm=arm,kind='grasp',native_frame=grasp[0])
     if event not in s['verified_events']:s['verified_events'].append(event)
   for role,mode in [('source',a['source_mode']),('target',a['target_mode'])]:
    if mode=='sim_point':
     f=a[f'{role}_frame'];key=a[f'{role}_point_id'];xyz=candidates[f][key]
     if role=='target':
      s['spatial_targets'].append(dict(arm=arm,native_frame=int(native['indices'][f]),world_xyz=xyz,
       point_id=key,coordinate_source='recorded_sim_actor_functional_point',description=a['target_description']))
     else:
      from robotwin50_native import project_path
      from build_visual_pair import calibration_at
      at=int(native['indices'][f]);rgb=decode_image(table[HEAD][f].as_py(),source['root'])
      uv=project_path(np.asarray([xyz]),calibration_at(native['intrinsic'],at,(3,3)),calibration_at(native['extrinsic'],at,(3,4)),rgb.shape)[0]
      if uv is None:d['unresolved']=True;d['note']+=' Selected source outside head view.'
      else:s['operation_points'].append(dict(arm=arm,semantic_role='source',reference_frame=f,
       uv_normalized=[uv[0]/(rgb.shape[1]-1),uv[1]/(rgb.shape[0]-1)],point_id=key,
       coordinate_source='recorded_sim_actor_functional_point',description=a['source_description']))
    if mode in ('image','surface'):
     f=a[f'{role}_frame'];uv=a[f'{role}_uv'];assert f in frames and all(0<=v<=1 for v in uv)
     s['operation_points'].append(dict(arm=arm,semantic_role=role,reference_frame=f,uv_normalized=uv,
      description=a[f'{role}_description'],coordinate_source='reviewed_destination_surface' if role=='target' else 'reviewed_manipulated_part'))
   if a['target_mode']=='demonstrated_tcp':
    f=a['target_frame'];assert 0<=f<len(prompts)
    s['spatial_targets'].append(dict(arm=arm,native_frame=int(native['indices'][f]),
     coordinate_source='reviewed_demonstrated_stage_goal',description=a['target_description']))
 label['visual_review_version']=VERSION;label['point_semantics']='source-disc_target-cross-v3'
 label.pop('visual_semantics_pending',None)
 label.pop('target_review_pending',None)
 if config.get('native_format')!='recorded_npz':
  from shake_targets import add_shake_targets
  endpoint_report=add_shake_targets(label,native)
  if any(r['status']=='needs_endpoint_review' for r in endpoint_report):
   for d in response['segments']:
    if any(x in segments[d['segment']]['semantic_phase'] for x in ('shake','shaking')):
     d['unresolved']=True;d['note']+=' Recorded shake endpoints need geometric review.'
 validate_labels(label,config['name'],ep,len(prompts))
 out.parent.mkdir(parents=True,exist_ok=True)
 backup=out.with_suffix('.before.json')
 if not backup.exists():backup.write_text(json.dumps(old,ensure_ascii=False,indent=2))
 record=dict(task=config['name'],episode=ep,version=VERSION,model=selected,seconds=time.time()-start,attempt=2 if previous else 1,
  status='needs_frames' if any(d['unresolved'] for d in response['segments']) else 'reviewed',response=response,
  evidence_frames=frames,source_sha256=hashlib.sha256(codepath.read_bytes()).hexdigest(),changed=label!=old)
 if record['status']=='reviewed':
  tmp=labelpath.with_suffix('.next');tmp.write_text(json.dumps(label,ensure_ascii=False,indent=2));tmp.replace(labelpath)
 out.write_text(json.dumps(record,ensure_ascii=False,indent=2));return record

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--tasks',nargs='*');p.add_argument('--limit',type=int);p.add_argument('--workers',type=int,default=4);p.add_argument('--model');p.add_argument('--gallery-first',action='store_true');p.add_argument('--gallery-only',action='store_true')
 a=p.parse_args();manifest=json.loads((a.root/'source_manifest.json').read_text());jobs=[]
 priority=['move_pillbottle_pad','hanging_mug','open_laptop','put_object_cabinet','handover_mic','handover_block','dump_bin_bigbin','move_playingcard_away']
 configs=sorted(manifest['sources'],key=lambda c:(priority.index(c['name']) if c['name'] in priority else 99,c['name']))
 for c in configs:
  if a.tasks and c['name'] not in a.tasks:continue
  episodes=sorted(int(f.stem.split('_')[-1]) for f in (a.root/'annotations'/c['name']).glob('episode_*.json'))
  for ep in episodes[:a.limit] if a.limit else episodes:jobs.append((c,ep))
 if a.gallery_first or a.gallery_only:
  gallery=json.loads((BASE/'results/multi-episode-review-1204/gallery.json').read_text())
  visible={(t['task'],e['episode']) for t in gallery['tasks'] for e in t['episodes']}
  if a.gallery_only:jobs=[pair for pair in jobs if (pair[0]['name'],pair[1]) in visible]
  jobs.sort(key=lambda pair:((pair[0]['name'],pair[1]) not in visible,pair[1],pair[0]['name']))
 rows=[];dest=a.root/'target-review-1205';dest.mkdir(exist_ok=True)
 def one(job):
  try:return review(*job,a.root,a.model)
  except Exception as e:
   path=dest/job[0]['name']/f'episode_{job[1]:06d}.json';old=json.loads(path.read_text()) if path.exists() else {}
   row=dict(task=job[0]['name'],episode=job[1],version=VERSION,status='error',error=repr(e),attempt=old.get('attempt',0)+1)
   path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(row));return row
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  pending=[pool.submit(one,job) for job in jobs]
  for future in concurrent.futures.as_completed(pending):
   row=future.result();rows.append(row)
   print(json.dumps({k:v for k,v in row.items() if k not in ('response','evidence_frames')},ensure_ascii=False),flush=True)
   (dest/'progress.json').write_text(json.dumps(dict(time=time.time(),total=len(jobs),finished=len(rows),reviewed=sum(r['status']=='reviewed' for r in rows))))
 result=dict(time=time.time(),episodes=len(rows),reviewed=sum(r['status']=='reviewed' for r in rows),rows=rows)
 (dest/f'report-{time.time_ns()}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 if rows and result['reviewed']==len(rows) and not a.tasks and not a.limit and not a.gallery_only:(a.root/'TARGET_REVIEW_COMPLETE.json').write_text(json.dumps({k:v for k,v in result.items() if k!='rows'}))
 # The bounded queue deliberately proceeds to its retry pass; completion is
 # certified only by TARGET_REVIEW_COMPLETE, never a queue-process exit code.
 return 0 if result['reviewed']==len(rows) or os.environ.get('RPENT_TARGET_QUEUE_CHILD')=='1' else 1
if __name__=='__main__':raise SystemExit(main())
