import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from collection_first_queue import collection_receipt, sft_ready


class QueueOrder(unittest.TestCase):
    def test_unique_trials_and_finished_recovery(self):
        rows=[dict(task=str(t),seed=s,status='natural_failure') for t in range(50) for s in range(64)]
        plan=dict(episodes=rows,output='collection')
        self.assertIsNone(collection_receipt(plan,dict(complete=False)))
        self.assertEqual(collection_receipt(plan,dict(complete=True,episodes=rows,time=1))['episodes'],3200)
        with self.assertRaises(ValueError):
            collection_receipt(plan,dict(complete=True,episodes=[*rows[:-1],rows[0]],time=1))
        rows[0]['recovery_deferred']=True
        with self.assertRaises(ValueError):
            collection_receipt(plan,dict(complete=True,episodes=rows,time=1))

    def test_training_needs_new_grpo_and_matching_joint_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); joint=base/'build'; release=base/'release'; handoff=base/'handoff'; cp=base/'new-run-step-300'
            joint.write_bytes(b'joint');handoff.write_text('{"time":2}');cp.write_text('{"step":300,"time":3}')
            self.assertFalse(sft_ready(joint,release,[cp],handoff))
            release.write_text(json.dumps(dict(published='date',dataset='robotwin50-visual-language-joint',
                url='https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/joint-test',build_sha256=hashlib.sha256(b'joint').hexdigest())))
            self.assertTrue(sft_ready(joint,release,[cp],handoff))
            cp.write_text('{"step":47,"time":3}')
            self.assertFalse(sft_ready(joint,release,[cp],handoff))
            cp.write_text('{"step":300,"time":1}')
            self.assertFalse(sft_ready(joint,release,[cp],handoff))


if __name__=='__main__': unittest.main()
