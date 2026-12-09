import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import size_prompt32_runtime as runtime
from size_prompt32_runtime import read_fallback


class Prompt32FallbackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name) / 'prompt-task-32'
        self.run = self.job / 'launches' / '12345-100'
        self.run.mkdir(parents=True)
        self.checkpoint(30000)
        self.latest = self.checkpoint(30500)
        self.checkpoint(30600, missing_rank=True)
        self.outcome(cleanup=True)

    def checkpoint(self, step, missing_rank=False):
        path = self.job / 'checkpoints' / f'global_step_{step}'
        path.mkdir(parents=True)
        (path / 'size_complete.json').write_text(json.dumps({'step': step, 'stage': self.job.name}))
        (path / 'size_policy.json').write_text(json.dumps({'kind': 'prompt', 'stage': 'task', 'rows': 32, 'step': step}))
        for name in ('size_prompt.pt', 'prompt-rank-0.pt', 'prompt-rank-1.pt'):
            if not (missing_rank and name == 'prompt-rank-1.pt'):
                (path / name).write_bytes(b'checkpoint')
        return path

    def outcome(self, cleanup, namespace='VisualSteeringSftSize', exit_code=1):
        (self.run / 'outcome.json').write_text(json.dumps({
            'namespace': namespace, 'cleanup_completed': cleanup, 'exit_code': exit_code,
        }))

    def oom(self, run, rank=0, operation='train'):
        (self.run / f'oom-rank-{rank}.json').write_text(json.dumps({
            'kind': 'cuda_oom', 'run': str(run.resolve()), 'rank': rank, 'operation': operation,
        }))

    def test_requires_oom_from_this_run_and_completed_cleanup(self):
        self.assertIsNone(read_fallback(self.job, self.run))
        self.oom(self.run.parent / 'other-run')
        self.assertIsNone(read_fallback(self.job, self.run))
        self.oom(self.run)
        self.outcome(cleanup=False)
        self.assertIsNone(read_fallback(self.job, self.run))
        self.outcome(cleanup=True, namespace='OtherJob')
        self.assertIsNone(read_fallback(self.job, self.run))
        self.outcome(cleanup=True, exit_code=0)
        self.assertIsNone(read_fallback(self.job, self.run))

    def test_train_or_save_oom_selects_latest_complete_checkpoint(self):
        for rank, operation in ((0, 'train'), (1, 'save')):
            with self.subTest(rank=rank, operation=operation):
                self.oom(self.run, rank, operation)
                result = read_fallback(self.job, self.run)
                self.assertIsNotNone(result)
                self.assertEqual(Path(result['checkpoint']), self.latest.resolve())
                (self.run / f'oom-rank-{rank}.json').unlink()

    def test_relaunch_advances_from_latest_complete_fallback_checkpoint(self):
        self.oom(self.run)
        decision = read_fallback(self.job, self.run)
        (self.job / runtime.FALLBACK).write_text(json.dumps(decision))
        layers = [2, 5, 8, 11, 14, 17]
        plan = {'recipe': {'rows': 32}, 'fallback_layers': layers, 'layers': list(range(12))}
        (self.job / runtime.PLAN).write_text(json.dumps(plan))
        cfg = SimpleNamespace(actor=SimpleNamespace(), runner=SimpleNamespace(max_steps=40000))
        with patch.object(runtime, 'JOB', self.job.resolve()), patch('size_batch32_policy.recipe', return_value=plan['recipe']):
            selected = runtime.configure(cfg, self.job, self.run.parent / 'retry')
            self.assertEqual(selected['mode'], 'retain6-micro16-fallback')
            self.assertEqual(cfg.actor.size_retained_layers, layers)
            self.assertEqual(cfg.actor.size_prompt32_fallback_resume, str(self.latest.resolve()))
            newer = self.checkpoint(30700)
            runtime.configure(cfg, self.job, self.run.parent / 'next-retry')
            self.assertEqual(cfg.actor.size_prompt32_fallback_resume, str(newer.resolve()))


if __name__ == '__main__':
    unittest.main()
