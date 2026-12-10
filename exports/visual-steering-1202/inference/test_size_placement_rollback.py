import unittest

from size_privileged_slots import ReversiblePlacementSlots


class ReversiblePlacementTest(unittest.TestCase):
    def setUp(self):
        self.xyz = [[-.25, 0., .77], [.23, 0., .76], [-.16, 0., .75]]
        self.rest = [[-.095, -.15, .77], [.015, -.15, .76], [.085, -.15, .75]]
        self.router = ReversiblePlacementSlots([pos[:] for pos in self.xyz])
        self.free = dict(left_gripper=1., right_gripper=1., left_tcp_pose=[-.4, .1, .9],
                         right_tcp_pose=[.4, .1, .9])
        self.before = self.free
        self.step = 0

    def tick(self, count, hand=None):
        state = self.free if hand is None else hand
        for _ in range(count):
            self.step += 1
            self.router.update(self.step, self.xyz, self.before, state)
            self.before = state

    def place(self, i):
        self.xyz[i] = self.rest[i][:]
        self.tick(4)

    def test_rollback_and_resume(self):
        self.place(2)
        self.place(1)
        self.assertEqual(self.router.active, "large")
        self.xyz[2] = [.23, -.09, .75]
        carrying = dict(self.free, left_gripper=.1, left_tcp_pose=self.xyz[0])
        self.tick(10, carrying)
        self.assertEqual(self.router.done, ["middle"])
        self.assertEqual(self.router.active, "large")
        self.tick(3)
        self.assertEqual(self.router.keys(), ("subtask_small", "task"))
        self.place(2)
        self.assertEqual(self.router.active, "large")
        self.place(0)
        self.assertIsNone(self.router.active)
        self.xyz[1] = [.19, -.15, .76]
        self.tick(8)
        self.assertEqual(self.router.active, "middle")
        self.place(1)
        self.assertEqual(self.router.keys(), ("task",))

    def test_jitter_return_and_shifted_row(self):
        self.place(2)
        self.place(1)
        self.xyz[2] = [.18, -.05, .75]
        self.tick(4)
        self.place(2)
        self.assertEqual(self.router.done, ["small", "middle"])
        self.xyz[2] = [.18, -.05, .75]
        carrying = dict(self.free, left_gripper=.1, left_tcp_pose=self.xyz[0])
        self.tick(8, carrying)
        self.assertEqual(self.router.done, ["middle"])
        self.place(2)
        self.assertEqual(self.router.active, "large")
        self.assertFalse(any(e.get("active") == "small" for e in self.router.events))
        # A shifted middle block is still properly ordered relative to the settled small block.
        self.xyz[2] = [.126, -.14, .75]
        self.xyz[1] = [.080, -.146, .76]
        self.tick(8)
        self.assertIn("middle", self.router.done)
        self.assertEqual(self.router.active, "large")


if __name__ == "__main__":
    unittest.main()
