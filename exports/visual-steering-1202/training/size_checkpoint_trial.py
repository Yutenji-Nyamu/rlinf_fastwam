"""Replay exactly the next optimization step after reloading one native asynchronous checkpoint."""
import json
from pathlib import Path
import shutil
import time

import torch
import torch.distributed as dist

from size_recompute_probe import cpu_shards, difference
from size_worker import SizeWorker


class SizeCheckpointTrial(SizeWorker):
    def trial_update(self, batch, parameters):
        self.optimizer.zero_grad(set_to_none=True)
        ctx = self.before_micro_batch(self.model, is_last_micro_batch=True)
        loss, _ = self.get_train_model_output(batch)
        with ctx:
            self.grad_scaler.scale(loss).backward()
        grads = cpu_shards(parameters, True)
        self.optimizer_step()
        self.optimizer.zero_grad(set_to_none=True)
        self.lr_scheduler.step()
        return float(loss.detach()), grads, cpu_shards(parameters, False)

    def measure_snapshot(self):
        self.model.train()
        dest = Path(self.cfg.actor.size_checkpoint_trial)
        source = Path(self.cfg.runner.resume_dir)
        step = int(source.name.removeprefix("global_step_"))
        folder = dest / "probe-copy" / source.name
        actor = folder / "actor"
        actor.mkdir(parents=True, exist_ok=True)
        parameters = [(n, p) for n,p in self.model.named_parameters() if p.requires_grad]
        batch = next(self.data_iter)
        self.optimizer.zero_grad(set_to_none=True)
        dist.barrier()
        start = time.monotonic()
        self.save_checkpoint(str(actor), step)
        pause = time.monotonic() - start
        first = self.trial_update(batch, parameters)
        overlapped = not (folder / "size_complete.json").is_file()
        self._size_writer.wait()
        receipt = json.loads((folder / "size_complete.json").read_bytes())
        self.load_checkpoint(str(actor))
        second = self.trial_update(batch, parameters)
        losses = [first[0], second[0]]
        gradients = difference(first[1], second[1])
        updated = difference(first[2], second[2])
        local = dict(rank=self._rank, return_seconds=pause, overlapped=overlapped,
                     losses=losses, grad_diff=gradients["max_abs"], params_diff=updated["max_abs"],
                     elements=updated["elements"])
        ranks = [None] * self._world_size
        dist.all_gather_object(ranks, local)
        if self._rank == 0:
            prior = [json.loads(m.read_bytes())["save_seconds"] for m in source.parent.glob("global_step_*/size_complete.json")
                     if int(m.parent.name.removeprefix("global_step_")) >= step-3000
                     and json.loads(m.read_bytes()).get("storage") is None]
            from statistics import median
            regular = median(prior)
            matched = all(x["losses"][0] == x["losses"][1] and x["grad_diff"] == 0 and x["params_diff"] == 0 for x in ranks)
            report = dict(applied=False, matched=matched, checkpoint=step, native_seconds=regular,
                          native_checkpoints=len(prior), receipt=receipt, ranks=ranks,
                          trainable_elements=sum(x["elements"] for x in ranks))
            verified = dest / "verified.json"
            verified.write_text(json.dumps(report,indent=2))
            from size_checkpoint_timing import refresh_decision
            refresh_decision(verified, source.parents[1], int(self.cfg.runner.save_interval))
            # Only the disposable, just-reloaded checkpoint under this trial is retired.
            if receipt["step"] == step and folder.parent == dest/"probe-copy":
                shutil.rmtree(folder)
        dist.barrier()
        return local
