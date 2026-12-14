"""CPU checks for the four short replays. No simulator, learner or real queue."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import sim_trial_queue as q
from sim_trial_twin import instrument


class FakeTwin:
    render_freq = crazy_random_light = False
    eval_video_path = None

    def __init__(self):
        self.arms = [object(), object()]
        self.robot = SimpleNamespace(_entity_qf=lambda arm:None,
            left_mplib_planner=SimpleNamespace(TOPP=lambda:None),
            right_mplib_planner=SimpleNamespace(TOPP=lambda:None))
        self.scene = SimpleNamespace(step=lambda:None)
        self.draws = 0

    def _update_render(self):
        self.draws += 1

    def check_success(self):
        return False

    def take_action(self):
        for _ in range(3):
            for _ in range(4):
                for arm in self.arms:
                    self.robot._entity_qf(arm)
            self.scene.step()
            self._update_render()
            self.check_success()
        self._update_render()

    gen_sparse_reward_data = take_action


class Trials(unittest.TestCase):
    def test_no_cross_tick_reuse(self):
        for route in ("TE","TG"):
            for change in ("ref","force","defer","repeat"):
                t = FakeTwin()
                counts, _ = instrument(t,route,change,True)
                t.take_action()
                self.assertEqual(counts["force_computed"],6 if change=="force" else 24)
                self.assertEqual(counts["score_checks"],3)
                self.assertEqual(counts["physics_ticks"],3)
                self.assertEqual(t.draws,1 if change=="defer" else 4)

    def test_handoff(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            done = root/"regrasp-v1/extend-50k/complete.json"
            done.parent.mkdir(parents=True)
            (root/"request.json").write_text("{}")
            summary = dict(results={key:dict(total=192) for key in ["final","best","early"]},return_to="27000")
            state = []
            mock = SimpleNamespace(status=lambda label,**data:state.append(data["cases"]))
            def record(key, path):
                return {label:dict(wall_s=0.01) for label in q.CASES[key][1]}
            with patch.object(q,"TRIAL",root), patch.object(q,"series",side_effect=record):
                q.after_regrasp(mock,root)
                summary["results"]["early"]["total"] = 191
                q.save(done,summary)
                q.after_regrasp(mock,root)
                self.assertFalse(state)
                summary["results"]["early"]["total"] = 192
                q.save(done,summary)
                q.after_regrasp(mock,root)
                q.after_regrasp(mock,root)
                self.assertEqual(state,[("TE","TG"),("DE","DG")])
                receipt = json.loads((root/"released.json").read_bytes())
                self.assertEqual((receipt["return_to"],receipt["incomplete"]),("27000",[]))


if __name__ == "__main__":
    unittest.main()
