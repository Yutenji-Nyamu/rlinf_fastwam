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
