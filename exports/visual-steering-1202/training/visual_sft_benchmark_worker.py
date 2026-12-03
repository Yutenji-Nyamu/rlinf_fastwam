"""Benchmark only: time the existing SFT update and record each rank's CUDA peak.

Install this new module as rlinf/workers/sft/visual_sft_benchmark_worker.py in
the task's isolated runtime. The production worker and training loop are unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import torch

from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker


class VisualSftBenchmarkWorker(FSDPVlaSftWorker):
    def run_training(self):
        assert self.cfg.runner.max_steps == 4
        assert self.global_batch_size in (16, 32, 64, 128) and self._world_size == 2
        assert self.cfg.runner.save_interval == -1
        device = torch.cuda.current_device()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started_wall = time.time()
        started = time.perf_counter()
        metrics = super().run_training()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        finished_wall = time.time()
        props = torch.cuda.get_device_properties(device)
        record = {
            "rank": int(self._rank),
            "step": int(self.global_step) + 1,
            "micro_batch_size": int(self.micro_batch_size),
            "global_batch_size": int(self.global_batch_size),
            "gradient_accumulation": int(self.gradient_accumulation),
            "seconds": elapsed,
            "started_wall": started_wall,
            "finished_wall": finished_wall,
            "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "max_memory_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "device_total_memory_bytes": props.total_memory,
            "device_name": props.name,
            "loss": float(metrics["loss"]),
            "grad_norm": float(metrics["grad_norm"]),
        }
        destination = Path(self.cfg.actor.benchmark_output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / f"rank{self._rank}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        return metrics
