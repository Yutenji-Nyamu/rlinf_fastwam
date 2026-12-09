"""Regression checks for diffusion draw order and guarded selection of a measured mode."""
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from size_batch32_policy import choose, paired_flow_draws, publish


class Draws:
    def __init__(self):
        self.rng=random.Random(991)
    def sample_noise(self,shape,device):
        return [[self.rng.random() for _ in range(shape[1])] for _ in range(shape[0])]
    def sample_time(self,count,device):
        return [self.rng.random() for _ in range(count)]


class Batch32Tests(unittest.TestCase):
    def test_same_draws_and_rng_after_update(self):
        original=Draws()
        expected_noise=original.sample_noise((16,3),None)
        expected_time=original.sample_time(16,None)
        next_value=original.rng.random()
        for micro in (16,8,4,2,1):
            model=Draws()
            noise,times=[],[]
            with paired_flow_draws(model,micro,16//micro):
                for _ in range(16//micro):
                    noise.extend(model.sample_noise((micro,3),None))
                    times.extend(model.sample_time(micro,None))
            self.assertEqual(noise,expected_noise)
            self.assertEqual(times,expected_time)
            self.assertEqual(model.rng.random(),next_value)

    def test_equivalence_and_memory_before_speed(self):
        def row(name,micro,rate,free,delta):
            diff=dict(ref_nonzero=1,max_abs=delta)
            return dict(status="ok",mode=name,micro=micro,windows_per_s=rate,
                        same_inputs=True,same_start=True,gradient=diff,update=diff,
                        checked_loss_diffs=[0,delta],
                        headroom_gib=[free,free],total_gib=[80,80])
        report=dict(reference_micro=16,cases=[row("base",16,30,10,0),row("oom-near",16,60,1,0),
                                             row("accum",8,40,8,1e-6)])
        different_loss=row("different-loss",16,50,10,0)
        different_loss["checked_loss_diffs"]=[0,0.125]
        report["cases"].append(different_loss)
        self.assertEqual(choose(report,[])["mode"],"base")
        self.assertEqual(choose(report,["accum"])["mode"],"accum")

    def test_twelve_layers_are_installed_from_both_actual_receipts(self):
        layers=[1,2,4,5,7,8,10,11,13,14,16,17]
        mode="retain12-micro16"
        diff=dict(ref_nonzero=4,max_abs=0)
        case=dict(mode=mode,status="ok",micro=16,retained=12,windows_per_s=42,
                  gradient=diff,update=diff,same_inputs=True,same_start=True,
                  headroom_gib=[7,7],total_gib=[80,80],checked_loss_diffs=[0,0])
        receipt=dict(retained=layers,micro_batch=16,accumulation=1)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"comparison-12.json"
            path.write_text(json.dumps(dict(recipe=dict(rows=32),cases=[case])))
            scratch=root/mode/"scratch"
            scratch.mkdir(parents=True)
            for rank in range(2):
                (scratch/f"activation-policy-rank-{rank}.json").write_text(json.dumps(receipt))
            decision=publish(path,root/"checks",[])
            self.assertEqual(json.loads(decision.read_text())["layers"],layers)
            (scratch/"activation-policy-rank-1.json").write_text(json.dumps(dict(receipt,retained=list(range(18)))))
            with self.assertRaises(ValueError):
                publish(path,root/"checks",[])


if __name__=="__main__":
    unittest.main()
