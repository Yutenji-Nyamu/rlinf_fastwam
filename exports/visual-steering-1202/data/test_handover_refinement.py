"""Regression: present a held object before advertising the receiver contact."""
from copy import deepcopy
import unittest
import numpy as np
from refine_receiver_stage import refine_handover_stage
from review_versions import expected_render_review,review_is_current


class HandoverTest(unittest.TestCase):
    def example(self, donor='left'):
        receiver='right' if donor=='left' else 'left'
        indices=100+np.arange(20)*2
        action=np.zeros((20,14));offset={'left':0,'right':7}
        for frame in (3,4,5):action[frame:,offset[donor]]+=.02
        for frame in (9,10,11):action[frame:,offset[receiver]]+=.02
        events=[dict(arm=donor,kind='grasp',native_frame=102),dict(arm=receiver,kind='grasp',native_frame=124)]
        label=dict(task='handover_block',segments=[
            dict(start_frame=a,end_frame=b,subtask_id=str(a),semantic_phase='mixed',instruction='mixed',arms=[donor,receiver],verified_events=deepcopy(events),operation_points=[{'old':True}])
            for a,b in [(0,2),(3,15),(16,19)]])
        return label,action,indices

    def test_both_donor_choices_split_before_first_receiver_command(self):
        for donor in ('left','right'):
            args=self.example(donor);original=deepcopy(args[0]);actions=args[1].copy()
            label,evidence=refine_handover_stage(*args)
            self.assertEqual([(s['start_frame'],s['end_frame']) for s in label['segments']],[(0,2),(3,8),(9,15),(16,19)])
            self.assertEqual(label['segments'][1]['arms'],[donor])
            self.assertEqual(label['segments'][1]['operation_points'],[])
            self.assertEqual(len(evidence['splits']),1)
            self.assertEqual(refine_handover_stage(label,*args[1:])[0],label)
            self.assertEqual(args[0],original);np.testing.assert_array_equal(actions,args[1])

    def test_simultaneous_motion_is_not_given_an_invented_serial_boundary(self):
        args=list(self.example());args[1][10:,0]+=.01
        label,evidence=refine_handover_stage(*args)
        self.assertEqual(evidence['splits'],[]);self.assertEqual(label,args[0])

    def test_gripper_opening_does_not_start_receiver_approach(self):
        args=list(self.example());args[1][4:,13]=.2
        _,evidence=refine_handover_stage(*args)
        self.assertEqual(evidence['splits'][0]['split'],9)

    def test_old_review_cannot_complete_new_contact_revision(self):
        config={'name':'handover_mic'};label={'visual_review_version':'task_goal_v4'}
        record=dict(status='reviewed',version='task_goal_v4',render_review='raw_and_stage_start_overlays_v1')
        self.assertFalse(review_is_current(record,label,config))
        record['render_review']=expected_render_review(config)
        self.assertTrue(review_is_current(record,label,config))
        label['target_review_pending']=True
        self.assertFalse(review_is_current(record,label,config))


if __name__=='__main__':unittest.main()
