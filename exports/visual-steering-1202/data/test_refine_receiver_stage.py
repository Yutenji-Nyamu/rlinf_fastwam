"""Focused CPU checks; execute on the experiment server."""
from copy import deepcopy
import unittest

import numpy as np

from refine_receiver_stage import refine_skillet_receiver_stage


def example(receiver='left',native_start=0,native_stride=1):
    bread='right' if receiver=='left' else 'left'
    indices=native_start+np.arange(20)*native_stride
    action=np.zeros((20,14),dtype=np.float32)
    offsets={'left':0,'right':7}
    for arm in ('left','right'):
        for frame in (2,3):action[frame:,offsets[arm]]+=.02
    for frame in (5,6,7):action[frame:,offsets[receiver]]+=.02
    for frame in (10,11,12,13):action[frame:,offsets[bread]]+=.02
    events=[dict(arm=arm,kind='grasp',native_frame=int(indices[1])) for arm in ('left','right')]
    events.append(dict(arm=bread,kind='release',native_frame=int(indices[14])))
    segments=[]
    for start,end,name in [(0,1,'acquire'),(2,14,'mixed'),(15,19,'done')]:
        segments.append(dict(start_frame=start,end_frame=end,subtask_id=name,
            instruction=name,arms=['left','right'],semantic_phase=name,
            verified_events=deepcopy(events),operation_points=[dict(old='stale')],
            spatial_targets=[],point_visibility={'left':{'source':True,'target':True}}))
    return dict(task='place_bread_skillet',segments=segments,visual_review_version='task_goal_v4'),action,indices,{'info':{'{a}':receiver}}


class ReceiverStageTest(unittest.TestCase):
    def test_split_uses_pre_action_boundary_and_preserves_other_segments(self):
        labels,action,indices,scene=example()
        original=deepcopy(labels);original_action=action.copy()
        new,report=refine_skillet_receiver_stage(labels,action,indices,scene)
        self.assertEqual(report['status'],'split')
        self.assertEqual(report['placement_start_frame'],10)
        self.assertEqual([(s['start_frame'],s['end_frame']) for s in new['segments']],[(0,1),(2,9),(10,14),(15,19)])
        self.assertEqual(new['segments'][0],labels['segments'][0])
        self.assertEqual(new['segments'][-1],labels['segments'][-1])
        self.assertEqual(labels,original)
        np.testing.assert_array_equal(action,original_action)
        self.assertNotIn('visual_review_version',new)
        self.assertTrue(new['target_review_pending'])
        for segment in new['segments'][1:3]:
            self.assertEqual(segment['operation_points'],[])
            self.assertFalse(any(p['source'] or p['target'] for p in segment['point_visibility'].values()))
        self.assertFalse(any(e['kind']=='release' for e in new['segments'][1]['verified_events']))

    def test_archived_right_receiver_and_subsampled_native_indices(self):
        args=example('right',100,2)
        new,report=refine_skillet_receiver_stage(*args)
        self.assertEqual(report['receiver_arm'],'right')
        self.assertEqual(report['placement_start_native_frame'],120)
        self.assertIn('left arm',new['segments'][2]['instruction'])

    def test_gripper_change_and_numeric_jitter_do_not_move_boundary(self):
        args=list(example())
        args[1][8:,6]=.1
        args[1][9:,7]+=1e-8
        _,report=refine_skillet_receiver_stage(*args)
        self.assertEqual(report['placement_start_frame'],10)

    def test_existing_separate_place_stage_is_not_split_again(self):
        labels,action,indices,scene=example()
        position=deepcopy(labels['segments'][1]);position['end_frame']=8
        place=deepcopy(labels['segments'][1]);place['start_frame']=9
        labels['segments'][1:2]=[position,place]
        new,report=refine_skillet_receiver_stage(labels,action,indices,scene)
        self.assertEqual(report['status'],'already_separated')
        self.assertEqual(new,labels)

    def test_nonserial_motion_requires_review_instead_of_guessing(self):
        args=list(example())
        args[1][:,0]=args[1][:,7]
        new,report=refine_skillet_receiver_stage(*args)
        self.assertEqual(report['status'],'needs_review')
        self.assertEqual(new,args[0])

    def test_missing_scene_arm_or_grasp_evidence_does_not_guess(self):
        labels,action,indices,_=example()
        self.assertEqual(refine_skillet_receiver_stage(labels,action,indices,{})[1]['status'],'needs_review')
        for segment in labels['segments']:
            segment['verified_events']=[e for e in segment['verified_events'] if e['kind']=='release']
        self.assertEqual(refine_skillet_receiver_stage(labels,action,indices,{'info':{'{a}':'left'}})[1]['status'],'needs_review')


if __name__=='__main__':unittest.main()
