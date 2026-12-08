"""Paired two-rank experiment on the normal size-task worker, in a disposable job."""
from collections import Counter
from contextlib import contextmanager
import json
import math
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.utils.checkpoint as checkpointing

from size_worker import SizeWorker


@contextmanager
def retain_joint_layers(layers):
    original = checkpointing.checkpoint
    calls = Counter()

    def apply(function, *args, **kwargs):
        if (function.__module__ == "openpi.models_pytorch.gemma_pytorch" and
                function.__name__ == "compute_layer_complete"):
            index = args[0]
            calls[index] += 1
            if index in layers:
                return function(*args)
        return original(function, *args, **kwargs)

    with patch.object(checkpointing, "checkpoint", apply):
        yield calls


def cpu_shards(parameters, gradient):
    result = {}
    for name, parameter in parameters:
        value = parameter.grad if gradient else parameter
        if value is not None and value.numel():
            flat = value.detach().reshape(-1).float().cpu().clone()
            if not torch.isfinite(flat).all():
                raise FloatingPointError(name)
            result[name] = flat
    return result


def difference(reference, values):
    if reference.keys() != values.keys():
        raise ValueError("Prompt shard layout changed")
    return {"elements": sum(x.numel() for x in reference.values()),
            "nonzero": sum(int(torch.count_nonzero(x)) for x in reference.values()),
            "max_abs": max((float((values[k]-v).abs().max()) for k,v in reference.items()), default=0.0)}


class SizeRecomputeWorker(SizeWorker):
    def measure_recompute(self):
        probe = self.cfg.actor.size_recompute
        dest, prior = Path(probe.output), Path(probe.checkpoint)
        if self._world_size != 2 or self.micro_batch_size != 16 or self.gradient_accumulation != 1:
            raise ValueError("Expected production B32 across two ranks")
        self.model.train()
        parameters = [(n,p) for n,p in self.model.named_parameters() if p.requires_grad]
        if not parameters or not all("size_prompts" in n for n,_ in parameters):
            raise ValueError("Run this comparison on the frozen-base prompt expert")
        batches = [next(self.data_iter), next(self.data_iter)]
        device = torch.cuda.current_device()
        reference = {}
        reports = []
        # Two passes in reverse order reduce bias from warm-up, clock and background load.
        selection = {0:(), 3:(2,8,14), 6:(2,5,8,11,14,17)}
        skip_six = False
        for count in (0,3,6,6,3,0):
            if count == 6 and skip_six:
                continue
            self.load_checkpoint(str(prior / "actor"))
            self.optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            timings, comparisons = [], []
            with retain_joint_layers(selection[count]) as calls:
                for i in range(14):
                    # Every mode uses the same two real rank-local batches and the same noise and times.
                    torch.manual_seed(46018 + 113*self._rank + i)
                    torch.cuda.synchronize(device)
                    dist.barrier()
                    started = time.perf_counter()
                    ctx = self.before_micro_batch(self.model, is_last_micro_batch=True)
                    loss, _ = self.get_train_model_output(batches[i % len(batches)])
                    with ctx:
                        self.grad_scaler.scale(loss).backward()
                    if i < 2:
                        gradients = cpu_shards(parameters, True)
                    self.optimizer_step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.lr_scheduler.step()
                    torch.cuda.synchronize(device)
                    seconds = time.perf_counter() - started
                    if i < 2:
                        weights = cpu_shards(parameters, False)
                        loss_value = float(loss.detach())
                        if not math.isfinite(loss_value):
                            raise FloatingPointError("Non-finite flow loss")
                        if i not in reference:
                            reference[i] = (loss_value, gradients, weights)
                        ref_loss, ref_grads, ref_weights = reference[i]
                        comparisons.append(dict(step=i+1, loss=loss_value, loss_abs=abs(ref_loss-loss_value),
                                                gradient=difference(ref_grads,gradients),
                                                updated_prompt=difference(ref_weights,weights)))
                    elif i >= 4:
                        timings.append(seconds)
                if not set(selection[count]).issubset(calls) or len(calls) != 18 or set(calls.values())!={14}:
                    raise RuntimeError(f"Unexpected joint-layer coverage: {calls}")
            allocated = torch.cuda.max_memory_allocated(device)
            reserved = torch.cuda.max_memory_reserved(device)
            reports.append(dict(retained=list(selection[count]), seconds=timings,
                                median_s=statistics.median(timings), allocated_bytes=allocated,
                                reserved_bytes=reserved, comparisons=comparisons, layers_seen=len(calls)))
            (dest / f"rank-{self._rank}.json").write_text(json.dumps(reports,indent=2))
            if count == 3 and len(reports)==2:
                free,_ = torch.cuda.mem_get_info(device)
                additional = max(allocated-reports[0]["allocated_bytes"], 0)
                enough = torch.tensor(int(free + torch.cuda.memory_reserved(device)-allocated > additional + 4*1024**3),
                                      device=device)
                dist.all_reduce(enough, op=dist.ReduceOp.MIN)
                skip_six = not bool(enough.item())
        return {"rank":self._rank,"blocks":len(reports)}
