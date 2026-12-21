"""Actor for the fresh-noise Direct bank. Keep the original GAR checkpoint layout."""
import json
from pathlib import Path
from types import MethodType
import torch
from endpoint141_bank import get_pair, spec
from endpoint141_direct import Direct141, forward, pair_bits
from gar_prefix130 import GarWorker125
from gar_checkpoint125 import WEIGHTS, load_weights
from size_worker import SizeWorker
from targets140 import sha, TEACHER


class Fresh141(Direct141):
    def model_provider_func(self):
        a = self.cfg.actor
        if (a.gar_parent or not a.gar_compact125 or not a.gar_shared130 or
                a.gar_prefix125 != "cache_full" or len(a.size_retained_layers) != 12):
            raise ValueError("Expected the autonomous cached drawer AE configuration")
        net = GarWorker125.model_provider_func(self)
        if self.job117.name != "gar141-direct" or self.job117.resolve() != self.job117:
            raise ValueError("Separate absolute student directory required")
        self.teacher = Path(a.teacher140)
        if sha(self.teacher / WEIGHTS) != TEACHER:
            raise ValueError("Teacher must be the selected 50k action expert")
        if sha(a.bank141) != a.bank_sha141:
            raise ValueError("Teacher data changed")
        self.bank141 = torch.load(a.bank141,weights_only=True,map_location="cpu",mmap=True)
        ids, meta = spec(self.cfg, self.cfg.runner.max_steps)
        if self.bank141["meta"] != meta or not torch.equal(self.bank141["frames"],torch.from_numpy(ids)):
            raise ValueError("Teacher order does not match training order")
        receipt = json.loads((self.job117/"recipe141.json").read_bytes())
        if receipt["target_sha"] != a.bank_sha141 or receipt["meta"] != meta:
            raise ValueError("Teacher recipe mismatch")
        if self.cfg.runner.resume_dir:
            if Path(self.cfg.runner.resume_dir).parent != self.job117/"checkpoints":
                raise ValueError("Only resume the current student")
        else:
            net.load_state_dict(load_weights(self.teacher/WEIGHTS), strict=True)
        net.sft_forward = MethodType(forward,net)
        return net

    def get_train_model_output(self, batch):
        if self._world_size != 2 or self.gradient_accumulation != 1 or len(batch[-1]) != 16:
            raise ValueError("B32 with two ranks required")
        z, goal = get_pair(self.bank141,batch,self._rank,self.step117)
        result = SizeWorker.get_train_model_output(self,(batch[0],*pair_bits(z,goal),batch[-1]))
        self.loss118.append(float(result[1]["loss"]))
        self.step117 += 1
        return result
