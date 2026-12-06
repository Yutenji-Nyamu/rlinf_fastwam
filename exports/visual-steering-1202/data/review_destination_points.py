"""Review every active arm's source/target from real frames and pinned expert code."""
from __future__ import annotations
import argparse,concurrent.futures,copy,hashlib,io,json,os,sys,time,traceback,zipfile
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE/'inference'),str(BASE/'data')]
from model_budget import probe_config
from robotwin50_pipeline import episode_data
from build_visual_pair import prepare_source,decode_image,HEAD
from robotwin50_language import validate_labels
from task_goal_geometry import fixed_task_goal_candidates,fixed_task_goal_provenance
from robotwin50_guidance import stage_grasp_frames

from review_versions import VERSION,RENDER_REVIEW,CONTACT_SUFFIX,expected_render_review,review_is_current,outdated_scan_alignment,unresolved_recorded_scan
@lru_cache(maxsize=8)
def archived_scenes(archive_path,prefix):
 with zipfile.ZipFile(archive_path) as archive:return json.loads(archive.read(prefix+'/scene_info.json'))
def obj(properties):
 return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)
S={'type':'string'};I={'type':'integer'};UV=dict(type='array',items={'type':'number'},minItems=2,maxItems=2)
ARM=obj(dict(arm=dict(type='string',enum=['left','right']),
 source_mode=dict(type='string',enum=['recorded_grasp','image','sim_point','none']),source_frame=I,source_uv=UV,source_point_id=S,source_description=S,
 target_mode=dict(type='string',enum=['surface','demonstrated_tcp','sim_point','none']),target_frame=I,target_uv=UV,target_point_id=S,target_description=S))
MOTION=obj(dict(arm=dict(type='string',enum=['left','right']),frame=I,uv=UV,description=S,
 visibility=dict(type='string',enum=['visible','offscreen']),edge_direction=S,phase_instruction=S))
STEP=obj(dict(segment=I,arms=dict(type='array',items=ARM),motion_targets=dict(type='array',items=MOTION),instruction=S,unresolved=dict(type='boolean'),note=S))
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
SOURCE: recorded_grasp is ONLY a grasp still to be performed in this phase. Once grasped, choose source=none:
never retain the old tabletop grasp point as a tracking dot. Already-held supporting arms need no source.
During handover mark the receiving hand's CURRENT grasp part, not the donor's old source. image uses a visible operated
part if no grasp event represents it; source_frame must be supplied; source_uv normalized within that raw image.
For receiver grasps near the head-image border, check the supplied wrist views to distinguish the held object's
exposed receiving part from the donor fingers. A visible lower handle is NOT evidence that the intended upper
receiving contact is in view. If that intended contact is beyond the head image, use its verified future grasp
as a direction-only edge source, rather than shifting it onto a nearby finger or arbitrarily onto the visible stem.
For lift_pot the expert pre-closes both grippers in the air before handle contact: no new grasp
transition represents that contact. Use image/sim_point at each handle during approach, none during lift.
Projected grasp candidates are supplied below when available. For a visible part, use recorded_grasp ONLY
when that proxy actually lands on the intended grasp/contact part. If it floats above/beside the object, choose image
at the real visible part, even when the proxy is inside the image. If the proxy is outside but the part is
visible, also choose image; do not push a visible-object source onto an edge. Geometry locates a proxy,
not object identity. This is especially important for thin roller handles and side/rim grasps.
If the contact part itself is genuinely outside the head view, a verified FUTURE grasp in this current
stage may supply recorded_grasp as an offscreen bearing: the renderer draws an edge disc with direction
language. Confirm the object/arm from the actual views and code; do not invent a grasp event or use this
exception when the object part is visible and the proxy alone is outside. Missing a visible head pixel
alone does not make an otherwise verified offscreen grasp unresolved.
none means released/finished or no object/contact relevant; never mark empty space as an object.
For direct pressing with an empty gripper, source=none plus a verified contact target cross is complete;
do not mark unresolved solely because there is no held source object. For scanning, the actual receiving
box face is the interaction target; a readable printed barcode is not required by the native task.
TARGET:
- surface: actual receiving surface/opening/action target: pad/coaster/plate/bowl center, basket interior,
  scale platform, rack support, mug peg engagement, drawer interior, stamp/block contact, barcode face,
  skillet interior. NOT wrist/TCP above it, basket handle, rack base or blank area. Earlier visible reference
  works for static targets occluded later. For a moving receiver choose its actual visible center at the
  START of this current stage, updating at the next stage observation. If that view is occluded, use a
  supplied nearby frame where the SAME receiver pose is visible (or its visible rim supports its center);
  do not reuse a different pre-movement pose. Never mark a future wrist location
  as its center. Keep the high-level receiving object identity stable through lift/transport.
- demonstrated_tcp: ONLY an intended free-space interaction location: aerial handover, lid/door/drawer opening,
  or a task whose goal itself is lifting/holding at that position. NEVER substitute a lift/transport TCP for
  a known receiving object, tool interaction surface, pouring bin, pan center or block. Choose the intended motion
  endpoint BEFORE withdrawal, never an unrelated later home pose. Geometry preserves out-of-view direction.
  target_uv=[0,0] is REQUIRED and UNUSED for this mode: the program projects the recorded 3D TCP itself.
  An offscreen/occluded TCP is therefore NOT unresolved when its intended endpoint frame is known from
  the actual motion and code. For an occluded button/contact target, the demonstrated press endpoint can
  also supply its measured contact location; choose the contact frame before retraction.
- none: idle/retreat, waiting support, or initial grasp before another arm creates the receiving surface.
  Do not carry a future release target through unrelated steps.
For an ordinary grasp-and-place cycle with an already defined destination, show BOTH source and destination
already in the grasp-approach segment, retaining the same destination during transport. Do not remove a
valid next target just because the phase name says grasp. Low-level approach/lift/transport phases do NOT
create new targets: the high-level interaction determines the cross. Hammer: block strike surface from
approach through striking, NEVER hammer head/TCP lift endpoint. Dump: receiving BIG BIN opening, NEVER
small-bin wrist endpoint. Bread/skillet: bread arm target is PAN INTERIOR CENTER at the current stage;
pan support hand need not have its own cross. Keep only still-pending targets; completion/retreat has none.
Only defer a destination whose meaning/pose depends on a different intervening step.
In bread/skillet, while the left hand repositions the pan and the right hand only waits holding bread,
the bread arm target is none: its receiving surface is moving because of an intervening supporting step.
When depositing bread begins, select the then-current pan interior center. Do not reuse its tabletop
coordinates in the intervening lift-and-position phase. Likewise omit arbitrary temporary holding/avoidance
TCP targets for the waiting shoe, scanner, burger or supporting hand.

Check: handover has pending donor grasp plus aerial target, then receiver grasp at that handover location,
then donor release and receiver final goal. Remove donor source once grasped; remove receiver source once received. The bin
task can have several transfers. Drawer has object grasp, opposite handle grasp, pull-open target, then object
inside the OPEN drawer; a closed handle is never the object's destination. Laptop/microwave require contact
source AND aerial opening endpoint, with actual release/regrasp stages preserved. Skillet/scanner require both
objects represented while acquiring them; once held, remove those consumed sources. Use the pan interior
or receiving box face, not a convenient grasp/wrist proxy. A support hand need not have any marker.
Basket tasks have receiving opening, subsequent handle grasp, then lifted basket endpoint. Shake has source
plus airborne goal and explicit alternating/rotation language; geometry later gives sequential endpoints,
not unordered extra crosses. For shake stages motion_targets must select the SAME visible bottle reference
part (e.g. cap/neck center) in each of the six supplied endpoint frames, with its actual normalized image UV.
This marks successive desired bottle positions, not wrist tracking. Each motion target also needs a short
phase_instruction describing THIS next half-stroke/tilt, not repeating the whole three-cycle instruction.
For a mixed shake-and-restore phase, retain the final restored holding pose as the arm's ordinary
demonstrated_tcp target at its actual final frame, alongside the six motion_targets. The program uses
that future restored pose only AFTER the sixth shake endpoint, never extends a past endpoint over the return.
Other phases use motion_targets=[]. If the bottle reference is completely beyond the image, set
visibility=offscreen, edge_direction to the visually supported direction, uv=[0,0] unused. The program
will use the recorded FUTURE motion endpoint only as a direction bearing and label it direction_only;
it is not a precise bottle endpoint. This confirmed offscreen case is not unresolved. If you cannot
determine even the direction or object identity, unresolved=true. Never invent a visible movement merely
to separate two offscreen directions. A 2D point alone is not an orientation. For offscreen targets use demonstrated
geometry; never invent a visible object at the edge. Verify the claimed part really appears in the chosen
frame. Required ambiguous surfaces/parts set unresolved=true rather than fabricated coordinates.

Pinned expert code (match actual branch and sequence):
{source}
Task: {config['name']}; original task: {prompts[0]}
Current inclusive canonical phases: {json.dumps(simple)}
Observed canonical frames: {frames}
'''

def simple_plate_arm(config,segments,indices,candidates,grasps,image_shape):
 if config['name']!='place_container_plate' or config.get('native_format')!='recorded_npz' or len(segments) not in (2,3):
  return None
 if len(grasps)!=1 or grasps[0]['outside']:return None
 from visual_guidance import _marker_dimensions
 dims=_marker_dimensions(image_shape)
 height,width=image_shape[:2]
 u,v=grasps[0]['uv_normalized']
 if min(u*(width-1),(1-u)*(width-1),v*(height-1),(1-v)*(height-1))<dims['radius_px']+dims['outline_px']:return None
 arm=grasps[0]['arm']
 first,place=segments[:2]
 events={(e['arm'],e['kind'],e['native_frame']) for s in segments for e in s.get('verified_events',[])}
 expected={(arm,'grasp',int(indices[first['end_frame']])),(arm,'release',int(indices[place['end_frame']]))}
 if events!=expected or any(s['arms']!=[arm] for s in (first,place)):return None
 if any('plate/functional:0' not in candidates.get(s['start_frame'],{}) for s in (first,place)):return None
 return arm


def matches_plate_evidence(response,arm,count):
 rows=sorted(response['segments'],key=lambda d:d['segment'])
 if [r['segment'] for r in rows]!=list(range(count)) or any(r['unresolved'] for r in rows):return False
 for i,row in enumerate(rows):
  arms=row['arms']
  if i==2:
   if any(a['arm']!=arm or a['source_mode']!='none' or a['target_mode']!='none' for a in arms):return False
   continue
  if len(arms)!=1:return False
  a=arms[0]
  if a['arm']!=arm or a['source_mode']!=('recorded_grasp' if i==0 else 'none'):return False
  if a['target_mode']!='sim_point' or a['target_point_id']!='plate/functional:0':return False
 return True


def review(config,ep,root,model=None,*,measurement=None):
 render_review=expected_render_review(config)
 out=root/'target-review-1205'/config['name']/f'episode_{ep:06d}.json'
 labelpath=root/'annotations'/config['name']/f'episode_{ep:06d}.json'
 label=json.loads(labelpath.read_text());old=copy.deepcopy(label)
 history=root/'revision-history/task-goal-v4'/config['name']/f'episode_{ep:06d}.before.json'
 if not history.exists():history.parent.mkdir(parents=True,exist_ok=True);history.write_text(json.dumps(old,ensure_ascii=False,indent=2))
 previous=json.loads(out.read_text()) if out.exists() else None
 if previous and review_is_current(previous,label,config):return previous
 geometry_upgrade=previous and (outdated_scan_alignment(previous,config) or unresolved_recorded_scan(previous,config))
 if previous and not geometry_upgrade and previous.get('response',{}).get('segments') and len(previous['response']['segments'])!=len(label['segments']):
  previous=None  # An upstream phase repair invalidates old per-segment frame requests.
 if previous and previous.get('status')=='reviewed' and label.get('visual_review_version')!=VERSION:previous=None
 if previous and previous.get('version')==VERSION:
  if review_is_current(previous,label,config):return previous
  if measurement is None and previous['status']!='reviewed' and previous.get('attempt',1)>=2 and previous.get('render_review')==render_review:return previous
 if previous and previous.get('version')!=VERSION:previous=None
 source=prepare_source(config);_,table,_,action,native,prompts=episode_data(config,source,ep)
 request=root/'requests'/config['name']/f'episode_{ep:06d}.json'
 execution=json.loads(request.read_text()).get('execution_context') if request.is_file() else None
 if (previous and previous.get('status')=='reviewed' and not label.get('target_review_pending')
     and (previous.get('render_review','')+CONTACT_SUFFIX==render_review or geometry_upgrade) and measurement is None):
  from recorded_contact_review import apply_recorded_contact
  shape=decode_image(table[HEAD][0].as_py(),source['root']).shape
  evidence=apply_recorded_contact(config,label,native,shape,execution)
  if evidence and (evidence['status']!='visual_review' or not evidence.get('reason')):
   validate_labels(label,config['name'],ep,len(prompts))
   label['execution_contact_version']=CONTACT_SUFFIX
   before=out.with_suffix('.before-execution-contact.json')
   if not before.exists():before.write_bytes(labelpath.read_bytes())
   previous.update(render_review=render_review,recorded_contact=evidence)
   for dest,data in ((labelpath,label),(out,previous)):
    tmp=dest.with_suffix('.next');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(dest)
   return previous
 receiver_refinement={}
 if config['name']=='place_bread_skillet' and config.get('native_format')!='recorded_npz':
  from refine_receiver_stage import refine_skillet_receiver_stage
  scenes=archived_scenes(config['native_archive'],config['native_file_template'].split('/data/')[0])
  label,receiver_refinement=refine_skillet_receiver_stage(label,action,native['indices'],scenes.get(f'episode_{ep}',scenes.get(f'episode{ep}')))
  if receiver_refinement['status']=='needs_review':raise ValueError('Receiver stage: '+receiver_refinement['reason'])
  if previous and receiver_refinement['status']=='split' and len(previous.get('response',{}).get('segments',[]))!=len(label['segments']):
   previous=copy.deepcopy(previous);previous['response']={'notes':'The mixed receiver-position/place stage has now been split from recorded commands.'}
 handover_refinement={}
 if config.get('native_format')!='recorded_npz':
  from refine_receiver_stage import refine_handover_stage
  label,handover_refinement=refine_handover_stage(label,action,native['indices'])
  if previous and handover_refinement['status']=='split':
   previous=copy.deepcopy(previous);previous['response']={'notes':'Mixed donor-presentation/receiver-acquisition stages were split using actual serial joint commands.'}
 segments=label['segments'];frames=sorted({0,len(prompts)-1,*[f for s in segments for f in
  (s['start_frame'],(s['start_frame']+s['end_frame'])//2,s['end_frame'])]})
 if config['name'] in ('shake_bottle','shake_bottle_horizontally'):
  from shake_targets import add_shake_targets
  add_shake_targets(label,native)
  frames=sorted(set(frames)|{int(np.argmin(abs(native['indices']-p['native_frame']))) for s in segments for p in s.get('spatial_targets',[]) if p.get('coordinate_source')=='recorded_alternating_shake_endpoint'})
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
 if receiver_refinement:prompt+='\nReceiver-stage command evidence (boundaries already applied): '+json.dumps(receiver_refinement)
 if handover_refinement.get('splits'):prompt+='\nHandover serial command evidence (boundaries already applied): '+json.dumps(handover_refinement)
 if label.get('shake_endpoint_review'):prompt+='\nActual shake endpoint frames: '+json.dumps(label['shake_endpoint_review'])
 candidates={f:dict(fixed_task_goal_candidates(config['name'])) for f in frames}
 for f in frames:
  if f>=len(native.get('scene_points',[])):continue
  for name,actor in native['scene_points'][f].items():
   for key,pose in actor.get('points',{}).items():
    candidates.setdefault(f,{})[name+'/'+key]=pose[:3]
 if any(candidates.values()):prompt+='\nSimulator or verified task-asset point candidates (frame -> point_id -> world xyz): '+json.dumps({f:p for f,p in candidates.items() if p})
 from robotwin50_native import project_path
 from build_visual_pair import calibration_at
 grasp_candidates=[]
 for i,s in enumerate(segments):
  at=int(native['indices'][s['start_frame']]);end=int(native['indices'][s['end_frame']])
  rgb=decode_image(table[HEAD][s['start_frame']].as_py(),source['root'])
  for event in s.get('verified_events',[]):
   ef=int(event['native_frame'])
   if event['kind']!='grasp' or not at<=ef<=end:continue
   uv=project_path(native['arms'][event['arm']]['tcp'][[ef],:3],calibration_at(native['intrinsic'],at,(3,3)),calibration_at(native['extrinsic'],at,(3,4)),rgb.shape,keep_outside=True)[0]
   if uv is not None:grasp_candidates.append(dict(segment=i,arm=event['arm'],native_frame=ef,uv_normalized=[uv[0]/(rgb.shape[1]-1),uv[1]/(rgb.shape[0]-1)],outside=not(0<=uv[0]<rgb.shape[1] and 0<=uv[1]<rgb.shape[0])))
 prompt+='\nProjected verified-grasp TCP proxies (not semantic object centers): '+json.dumps(grasp_candidates)
 # Inspect what the shared renderer actually produces, not merely the label JSON.
 # Raw images above remain the coordinate reference; these overlays are prior
 # predictions that the reviewer is explicitly asked to correct.
 from robotwin50_pipeline import frame_geometry
 from visual_guidance import render_guidance
 marked_frames=[]
 for s in segments:
  f=s['start_frame'];raw=decode_image(table[HEAD][f].as_py(),source['root'])
  marked=render_guidance(raw,frame_geometry(native,f,s,raw,segments))
  buf=io.BytesIO();Image.fromarray(marked).save(buf,format='PNG');images.append(buf.getvalue());marked_frames.append(f)
 prompt+='\nAfter the raw head images come the CURRENT GENERATED OVERLAYS for stage-start frames '+json.dumps(marked_frames)+'. They are previous predictions, not truth. Check missing points, points floating off the visible object, stale sources and wrong receiver goals; correct them using the raw images and code. All uv still refer to the full raw head image.'
 critical_frames=set();views=[]
 for g in grasp_candidates:
  s=segments[g['segment']]
  receiving=len(s['arms'])>1 and any(w in (s['semantic_phase']+' '+s['instruction']).lower() for w in ('receiv','handover','transfer'))
  if g['outside'] or any(v<.08 or v>.92 for v in g['uv_normalized']) or receiving:
   critical_frames.update((s['start_frame'],(s['start_frame']+s['end_frame'])//2))
 if previous or critical_frames:
  # Wrist views help identify occluded objects and contacts, while all image
  # coordinates remain in the head camera. Only uncertain stages need extras.
  wrist_frames=sorted(critical_frames|{f for d in (previous or {}).get('response',{}).get('segments',[]) if d['unresolved']
   for s in [segments[d['segment']]] for f in (s['start_frame'],(s['start_frame']+s['end_frame'])//2,s['end_frame'])})
  views=[]
  for f in wrist_frames:
   for camera in ('cam_left_wrist','cam_right_wrist'):
    rgb=decode_image(table['observation.images.'+camera][f].as_py(),source['root'])
    buf=io.BytesIO();Image.fromarray(rgb).save(buf,format='PNG');images.append(buf.getvalue());views.append([f,camera])
  if views:prompt+='\nAfter the raw head images AND generated overlays, these raw wrist images are supplied for object/contact verification: '+json.dumps(views)+'. Never return wrist coordinates as head uv. Use recorded geometry for a head-occluded goal when its contact/motion endpoint is verified.'
 if execution:prompt+='\nACTUAL COLLECTED EXECUTION: follow recorded tool spans and observed frames. Program source can contain later planned calls that never ran after native success; never describe them as executed motion. Defer a scanner target until the receiving box is presented. A still device can have an approaching hand; compare actual arm movement before marking idle. '+json.dumps(execution)
 if previous:prompt+='\nPrior unresolved observations: '+previous.get('response',{}).get('notes',previous.get('error',''))
 if previous and previous.get('human_review_feedback'):prompt+='\nHuman visual review of the generated marked frames: '+previous['human_review_feedback']
 start=time.time()
 out.parent.mkdir(parents=True,exist_ok=True)
 attempt=2 if previous else 1
 if measurement is None:
  from rpent.planner.codex import run_probe_turn
  plate_arm=simple_plate_arm(config,segments,native['indices'],candidates,grasp_candidates,rgb.shape) if not previous and not model else None
  role='simple_plate_review' if plate_arm else ('review' if previous else 'point_review')
  cfg,selected=probe_config(role,model=model)
  response=json.loads(run_probe_turn(cfg,prompt=prompt,model=selected['model'],timeout_s=300,image_bytes=images,output_schema=SCHEMA))
  if plate_arm and not matches_plate_evidence(response,plate_arm,len(segments)):
   out.with_suffix('.plate-candidate.json').write_text(json.dumps(dict(model=selected,response=response),ensure_ascii=False))
   cfg,selected=probe_config('point_review',model=model)
   response=json.loads(run_probe_turn(cfg,prompt=prompt,model=selected['model'],timeout_s=300,image_bytes=images,output_schema=SCHEMA))
  elif plate_arm:
   # This route verifies only the recorded grasp and plate geometry.
   for part in response['segments']:
    stage=segments[part['segment']]
    part['instruction']=stage['instruction']
    for arm_spec in part['arms']:
     if arm_spec['target_mode']=='sim_point':arm_spec['target_frame']=stage['start_frame']
  out.with_suffix(f'.attempt-{attempt}.json').write_text(json.dumps(dict(model=selected,response=response,evidence_frames=frames),ensure_ascii=False,indent=2))
 else:
  prior=json.loads(out.with_suffix('.attempt-2.json').read_bytes())
  selected=prior['model'];response=prior['response']
  baseline=out.with_suffix('.pre-measurement.json')
  if not baseline.exists():baseline.write_bytes(out.read_bytes())
  from expert_anchor_review import apply_receiver_measurement
  if 'pad_center_world' in measurement:
   apply_receiver_measurement(response,measurement,candidates)
 assert sorted(d['segment'] for d in response['segments'])==list(range(len(segments)))
 all_events=[e for s in segments for e in s.get('verified_events',[])]
 for d in response['segments']:
  s=segments[d['segment']];assert len({a['arm'] for a in d['arms']})==len(d['arms'])
  s['instruction']=d['instruction'];s['arms']=[a['arm'] for a in d['arms']]
  s['point_contract']=VERSION
  s['operation_points']=[];s['spatial_targets']=[];s['point_visibility']={}
  for a in d['arms']:
   arm=a['arm'];s['point_visibility'][arm]=dict(source=a['source_mode']!='none',target=a['target_mode']!='none')
   if a['source_mode']=='recorded_grasp':
    at=int(native['indices'][s['start_frame']]);end=int(native['indices'][s['end_frame']])
    grasps=stage_grasp_frames(all_events,arm,native_start=at,native_end=end)
    if not grasps:d['unresolved']=True;d['note']+=' No verified grasp inside this stage for requested recorded source.'
    else:
     event=dict(arm=arm,kind='grasp',native_frame=grasps[0])
     if event not in s['verified_events']:s['verified_events'].append(event)
   for role,mode in [('source',a['source_mode']),('target',a['target_mode'])]:
    if mode=='sim_point':
     f=a[f'{role}_frame'];key=a[f'{role}_point_id'];xyz=candidates[f][key]
     if role=='target':
      s['spatial_targets'].append(dict(arm=arm,native_frame=int(native['indices'][f]),world_xyz=xyz,
       point_id=key,coordinate_source=('calibrated_receiver_surface' if measurement and key=='pad_surface_center' else 'fixed_task_asset_opening_geometry' if key in fixed_task_goal_candidates(config['name']) else 'recorded_sim_actor_functional_point'),description=a['target_description']))
     else:
      from robotwin50_native import project_path
      from build_visual_pair import calibration_at
      at=int(native['indices'][f]);rgb=decode_image(table[HEAD][f].as_py(),source['root'])
      uv=project_path(np.asarray([xyz]),calibration_at(native['intrinsic'],at,(3,3)),calibration_at(native['extrinsic'],at,(3,4)),rgb.shape,keep_outside=True)[0]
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
 label['visual_review_version']=VERSION;label['point_semantics']='source-disc_target-cross-v4'
 label.pop('visual_semantics_pending',None)
 label.pop('target_review_pending',None)
 if config.get('native_format')!='recorded_npz':
  from shake_targets import add_shake_targets,is_shake_phase,offscreen_bearing_agrees
  endpoint_report=add_shake_targets(label,native)
  for d in response['segments']:
   s=segments[d['segment']]
   for p in s.get('spatial_targets',[]):
    if p.get('coordinate_source')!='recorded_alternating_shake_endpoint':continue
    f=int(np.argmin(abs(native['indices']-p['native_frame'])))
    match=next((x for x in d['motion_targets'] if x['arm']==p['arm'] and x['frame']==f),None)
    if match is None:d['unresolved']=True;d['note']+=' Need actual bottle reference UV at shake endpoint '+str(f)
    else:
     assert f in frames
     p['motion_phase_instruction']=match.get('phase_instruction','')
     if match.get('visibility','visible')=='offscreen':
      at=int(native['indices'][f]);rgb=decode_image(table[HEAD][f].as_py(),source['root'])
      xyz=native['arms'][p['arm']]['tcp'][[at],:3]
      cap=measurement.get('motion_world',{}).get(str(f)) if measurement else None
      if cap is not None:xyz=np.asarray([cap])
      uv=project_path(xyz,calibration_at(native['intrinsic'],at,(3,3)),calibration_at(native['extrinsic'],at,(3,4)),rgb.shape,keep_outside=True)[0]
      direction='' if uv is None else '-'.join(v for v in ('top' if uv[1]<0 else 'bottom' if uv[1]>=rgb.shape[0] else '', 'left' if uv[0]<0 else 'right' if uv[0]>=rgb.shape[1] else '') if v)
      if not offscreen_bearing_agrees(match['edge_direction'],direction):
       d['unresolved']=True;d['note']+=' Offscreen bottle direction and future motion bearing disagree at '+str(f)
      p.update(coordinate_source='recorded_future_tcp_bearing',direction_only=True,description=match['description'],review_edge_direction=match['edge_direction'])
      if cap is not None:p.update(coordinate_source='calibrated_future_bottle_cap_bearing',world_xyz=cap)
     else:
      assert all(0<=v<=1 for v in match['uv'])
      p.update(uv_normalized=match['uv'],coordinate_source='reviewed_bottle_motion_goal',description=match['description'])
  if any(r['status']=='needs_endpoint_review' for r in endpoint_report):
   for d in response['segments']:
    if is_shake_phase(segments[d['segment']]['semantic_phase']):
     d['unresolved']=True;d['note']+=' Recorded shake endpoints need geometric review.'
 recorded_contact=None
 if render_review.endswith(CONTACT_SUFFIX):
  from recorded_contact_review import apply_recorded_contact
  recorded_contact=apply_recorded_contact(config,label,native,rgb.shape,execution)
  label['execution_contact_version']=CONTACT_SUFFIX
 validate_labels(label,config['name'],ep,len(prompts))
 out.parent.mkdir(parents=True,exist_ok=True)
 backup=out.with_suffix('.before.json')
 if not backup.exists():backup.write_text(json.dumps(old,ensure_ascii=False,indent=2))
 record=dict(task=config['name'],episode=ep,version=VERSION,render_review=render_review,receiver_refinement=receiver_refinement,handover_refinement=handover_refinement,model=selected,seconds=time.time()-start,attempt=2 if previous else 1,
  status='needs_frames' if any(d['unresolved'] for d in response['segments']) else 'reviewed',response=response,
  evidence_frames=frames,wrist_evidence=views,grasp_candidates=grasp_candidates,source_sha256=hashlib.sha256(codepath.read_bytes()).hexdigest(),
  fixed_geometry=fixed_task_goal_provenance(config['name']),changed=label!=old)
 if measurement is not None:record['calibrated_target_review']=measurement
 if recorded_contact:record['recorded_contact']=recorded_contact
 if unresolved_recorded_scan(record,config):
  record['status']='needs_frames'
  record['geometry_review_reason']=recorded_contact['reason']
 if record['status']=='reviewed':
  tmp=labelpath.with_suffix('.next');tmp.write_text(json.dumps(label,ensure_ascii=False,indent=2));tmp.replace(labelpath)
 else:
  old['target_review_pending']='Current rendered-label review needs further evidence.'
  tmp=labelpath.with_suffix('.next');tmp.write_text(json.dumps(old,ensure_ascii=False,indent=2));tmp.replace(labelpath)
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
 deferred=[]
 owner=BASE/'results/contact-generalization-1205.json'
 if a.root.name=='robotwin50' and owner.exists() and os.environ.get('CONTACT_GENERALIZATION_CHILD')!='1':
  proc=Path('/proc')/str(json.loads(owner.read_text()).get('pid',0))/'cmdline'
  if proc.exists() and b'start_contact_generalization_1205.py' in proc.read_bytes():
   deferred=[j for j in jobs if j[0]['name'] in ('handover_mic','handover_block')]
   jobs=[j for j in jobs if j not in deferred]
   print(json.dumps(dict(deferred_to_existing_contact_worker=len(deferred))),flush=True)
 rows=[];dest=a.root/'target-review-1205';dest.mkdir(exist_ok=True)
 def one(job):
  try:
   result=review(*job,a.root,a.model)
   if (job[0].get('native_format')=='recorded_npz' and (a.root/'selected.json').is_file()
       and result.get('status')=='needs_frames' and result.get('attempt')==1):
    return review(*job,a.root,a.model)
   return result
  except Exception as e:
   path=dest/job[0]['name']/f'episode_{job[1]:06d}.json';old=json.loads(path.read_text()) if path.exists() else {}
   row=dict(task=job[0]['name'],episode=job[1],version=VERSION,status='error',error=repr(e),traceback=traceback.format_exc(limit=4),attempt=old.get('attempt',0)+1)
   path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(row));return row
 with concurrent.futures.ThreadPoolExecutor(max_workers=min(a.workers,4)) as pool:
  pending=[pool.submit(one,job) for job in jobs]
  for future in concurrent.futures.as_completed(pending):
   row=future.result();rows.append(row)
   print(json.dumps({k:v for k,v in row.items() if k not in ('response','evidence_frames')},ensure_ascii=False),flush=True)
   (dest/'progress.json').write_text(json.dumps(dict(time=time.time(),total=len(jobs),finished=len(rows),reviewed=sum(r['status']=='reviewed' for r in rows))))
 result=dict(time=time.time(),episodes=len(rows),reviewed=sum(r['status']=='reviewed' for r in rows),rows=rows)
 (dest/f'report-{time.time_ns()}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 if rows and result['reviewed']==len(rows) and not deferred and not a.tasks and not a.limit and not a.gallery_only:
  complete={k:v for k,v in result.items() if k!='rows'};complete['version']=VERSION
  (a.root/'TARGET_REVIEW_COMPLETE.json').write_text(json.dumps(complete))
  (a.root/'TASK_GOAL_V4_COMPLETE.json').write_text(json.dumps(complete))
 # The bounded queue deliberately proceeds to its retry pass; completion is
 # certified only by TARGET_REVIEW_COMPLETE, never a queue-process exit code.
 return 0 if result['reviewed']==len(rows) or os.environ.get('RPENT_TARGET_QUEUE_CHILD')=='1' else 1
if __name__=='__main__':raise SystemExit(main())
