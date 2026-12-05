"""CPU checks for the static receiver geometry; run on the experiment server."""
import unittest

from task_goal_geometry import (
    DUSTBIN_RING_XZ_BOUNDS, DUSTBIN_RIM_LOCAL_Y,
    dustbin_opening_world, fixed_task_goal_candidates, fixed_task_goal_provenance,
)


class FixedReceiverGeometryTest(unittest.TestCase):
    def test_ring_centers_agree_and_target_is_mouth_not_origin_or_tcp(self):
        centers = [[(a+b)/2 for a,b in zip(lo,hi)] for lo,hi in DUSTBIN_RING_XZ_BOUNDS]
        self.assertLess(max(abs(a-b) for a,b in zip(*centers)), 1e-8)
        x,y,z = dustbin_opening_world()
        self.assertLess(abs(x+0.45), 0.002)
        self.assertLess(abs(y), 0.003)
        self.assertTrue(0.72 < z < 0.74)
        self.assertGreater(abs(z-1.05), 0.3)  # pouring action TCP is not the mouth

    def test_task_quaternion_axis_mapping_and_height_bias(self):
        # Explicit quaternion [.5,.5,.5,.5] rotation matrix, independent of
        # the helper's axis shorthand: R = [[0,0,1],[1,0,0],[0,1,0]].
        cx,cz = [sum((lo[i]+hi[i])/2 for lo,hi in DUSTBIN_RING_XZ_BOUNDS)/2 for i in (0,1)]
        local = [cx*0.2, DUSTBIN_RIM_LOCAL_Y*0.2, cz*0.2]
        rotation = [[0,0,1],[1,0,0],[0,1,0]]
        expected = [sum(a*b for a,b in zip(row,local))+p for row,p in zip(rotation,[-0.45,0,-0.02])]
        for actual,want in zip(dustbin_opening_world(table_z_bias=-0.02),expected):
            self.assertAlmostEqual(actual,want,places=12)

    def test_verified_tasks_share_clean_receiver_with_separate_sources(self):
        points = fixed_task_goal_candidates('dump_bin_bigbin')
        self.assertEqual(list(points), ['dustbin/opening_center'])
        self.assertEqual(fixed_task_goal_candidates('put_bottles_dustbin'), points)
        self.assertEqual(fixed_task_goal_candidates('handover_mic'), {})
        evidence = fixed_task_goal_provenance('put_bottles_dustbin')
        self.assertIn('envs/put_bottles_dustbin.py', evidence['source_sha256'])
        self.assertNotIn('envs/dump_bin_bigbin.py', evidence['source_sha256'])
        self.assertEqual(evidence['actor_height_bias'], 'none_direct_scene')

    def test_direct_scene_receiver_does_not_inherit_random_table_height(self):
        key = 'dustbin/opening_center'
        clean = fixed_task_goal_candidates('put_bottles_dustbin')[key]
        biased_table = fixed_task_goal_candidates('put_bottles_dustbin',table_z_bias=-0.02)[key]
        self.assertEqual(biased_table, clean)
        dump = fixed_task_goal_candidates('dump_bin_bigbin',table_z_bias=-0.02)[key]
        self.assertEqual(dump[:2],clean[:2])
        self.assertAlmostEqual(dump[2],clean[2]-0.02,places=12)


if __name__ == '__main__':
    unittest.main()
