"""Classify a disposable update or capture one explicitly scheduled production update."""
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from collections import Counter
import torch
from size_activation_policy import retain_joint_layers


def trace_live_update(worker, update):
    """Observe one scheduled update without replaying or changing its minibatch."""
    from torch.profiler import profile, ProfilerActivity
    dest=Path(worker.cfg.runner.logger.log_path)
    try:
        timeline=profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        timeline.start()
    except RuntimeError as exc:
        print(f"Optional update trace unavailable: {exc}", flush=True)
        return update()
    try:
        result=update()
    finally:
        try:
            timeline.stop()
            path=dest/f"step-{worker.global_step}-rank-{worker._rank}.json.gz"
            timeline.export_chrome_trace(str(path))
        except (RuntimeError,OSError) as exc:
            print(f"Optional update trace could not be saved: {exc}", flush=True)
    return result

def profile_update(worker, batch, dest, layers):
    from torch.profiler import profile, ProfilerActivity
    try:
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as trace:
            with retain_joint_layers(layers):
                ctx=worker.before_micro_batch(worker.model,is_last_micro_batch=True)
                loss,_=worker.get_train_model_output(batch)
                with ctx:
                    worker.grad_scaler.scale(loss).backward()
            worker.optimizer_step()
            worker.optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        totals=Counter()
        names=Counter()
        with TemporaryDirectory(dir=dest) as scratch:
            path=Path(scratch)/"timeline.json"
            trace.export_chrome_trace(str(path))
            events=json.loads(path.read_bytes())["traceEvents"]
        for ev in events:
            if ev.get("cat") not in ("kernel","gpu_memcpy","gpu_memset") or ev.get("ph")!="X":
                continue
            label=ev["name"].lower()
            if any(s in label for s in ("nccl","all_gather","reduce_scatter")):family="distributed collectives"
            elif any(s in label for s in ("fmha","flash","attention")):family="attention"
            elif any(s in label for s in ("gemm","cutlass","matmul","cublas","xmma","nvjet")):family="matrix multiplication"
            elif any(s in label for s in ("memcpy","memset","copy_")):family="copy and memory"
            else:family="other kernels"
            usec=ev["dur"]
            totals[family]+=usec
            names[ev["name"]]+=usec
        report={"measurement":"physical device kernels and memory events; durations may overlap", "summed_kernel_us":dict(totals),"top_kernels_us":names.most_common(16)}
    except (RuntimeError,ImportError) as exc:
        report={"profiler_unavailable":str(exc)[:400]}
    (dest/f"kernel-profile-{worker._rank}.json").write_text(json.dumps(report,indent=2))
