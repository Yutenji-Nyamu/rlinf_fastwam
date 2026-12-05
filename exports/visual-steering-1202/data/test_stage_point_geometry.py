import copy
import numpy as np
from robotwin50_pipeline import frame_geometry

def test_closed_drawer_does_not_show_later_object_release_goal():
 native=dict(indices=np.arange(4),intrinsic=np.array([[100.,0,160],[0,100,120],[0,0,1]]),
  extrinsic=np.c_[np.eye(3),np.zeros(3)],arms={'left':{'tcp':np.array([[0,0,1],[.1,0,1],[.2,0,1],[.3,0,1]])}})
 current=dict(arms=['left'],start_frame=0,end_frame=3,verified_events=[dict(arm='left',kind='grasp',native_frame=0),dict(arm='left',kind='release',native_frame=3)],point_visibility={'left':{'source':True,'target':False}})
 before=copy.deepcopy(current);rgb=np.zeros((240,320,3),np.uint8)
 points=frame_geometry(native,0,current,rgb,[current])['event_points']
 assert [p['kind'] for p in points]==['source'] and current==before
 current['point_visibility']['left']['target']=True
 current['spatial_targets']=[dict(arm='left',native_frame=2,start_frame=0,end_frame=1,description='first endpoint'),dict(arm='left',native_frame=3,start_frame=2,end_frame=3,description='second endpoint')]
 destinations=[]
 for frame in [1,2]:
  targets=[p for p in frame_geometry(native,frame,current,rgb,[current])['event_points'] if p['kind']=='target']
  assert len(targets)==1;destinations.append(targets[0]['uv'])
 assert destinations==[[180.,120.],[190.,120.]]

def test_functional_surface_overrides_release_height_and_keeps_provenance():
 native=dict(indices=np.arange(2),intrinsic=np.array([[100.,0,160],[0,100,120],[0,0,1]]),
  extrinsic=np.c_[np.eye(3),np.zeros(3)],arms={'left':{'tcp':np.array([[0,0,1],[.4,.4,1]])}})
 s=dict(arms=['left'],start_frame=0,end_frame=1,verified_events=[dict(arm='left',kind='grasp',native_frame=0),dict(arm='left',kind='release',native_frame=1)],
  spatial_targets=[dict(arm='left',native_frame=0,world_xyz=[.1,.2,1],point_id='pad/functional:1',coordinate_source='recorded_sim_actor_functional_point',description='pad surface')])
 target=next(p for p in frame_geometry(native,0,s,np.zeros((240,320,3),np.uint8),[s])['event_points'] if p['kind']=='target')
 assert target['uv']==[170.,140.] and target['point_id']=='pad/functional:1'

def test_offscreen_receiver_grasp_is_retained_as_disc_with_actual_coordinate():
 native=dict(indices=np.arange(2),intrinsic=np.array([[100.,0,160],[0,100,120],[0,0,1]]),
  extrinsic=np.c_[np.eye(3),np.zeros(3)],arms={'right':{'tcp':np.array([[0,-2,1],[0,-2,1]])}})
 s=dict(arms=['right'],start_frame=0,end_frame=1,verified_events=[dict(arm='right',kind='grasp',native_frame=1)])
 points=frame_geometry(native,0,s,np.zeros((240,320,3),np.uint8),[s])['event_points']
 assert len(points)==1 and points[0]['kind']=='source'
 assert points[0]['uv']==[160.,-80.] and points[0]['outside_image'] and points[0]['edge_direction']=='top'
 from visual_guidance import guidance_language_hint,ARM_RGB
 assert 'edge disc' in guidance_language_hint(dict(event_points=points))
 assert ARM_RGB=={'left':(255,0,255),'right':(0,255,255)}

def test_next_motion_goal_can_be_visible_or_direction_only_without_tracking():
 native=dict(indices=np.arange(3),intrinsic=np.array([[100.,0,160],[0,100,120],[0,0,1]]),
  extrinsic=np.c_[np.eye(3),np.zeros(3)],arms={'left':{'tcp':np.array([[0,0,1],[0,-2,1],[0,-2,1]])}})
 s=dict(arms=['left'],start_frame=0,end_frame=2,verified_events=[],spatial_targets=[
  dict(arm='left',native_frame=1,start_frame=0,end_frame=1,direction_only=True,coordinate_source='recorded_future_tcp_bearing',description='upper goal',motion_phase_instruction='Tilt upward.'),
  dict(arm='left',native_frame=2,start_frame=2,end_frame=2,uv_normalized=[.3,.4],coordinate_source='reviewed_bottle_motion_goal',description='lower bottle endpoint',motion_phase_instruction='Tilt back down.')])
 rgb=np.zeros((240,320,3),np.uint8)
 a=frame_geometry(native,0,s,rgb,[s]);b=frame_geometry(native,2,s,rgb,[s])
 assert a['event_points'][0]['direction_only'] and a['event_points'][0]['outside_image']
 assert b['event_points'][0]['uv']==[.3*319,.4*239] and not b['event_points'][0]['direction_only']
 from visual_guidance import guidance_language_hint
 assert 'not a precise bottle endpoint' in guidance_language_hint(a) and 'Tilt upward.' in guidance_language_hint(a)
 assert 'Tilt back down.' in guidance_language_hint(b)
