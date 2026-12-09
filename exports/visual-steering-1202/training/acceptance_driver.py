"""Run existing SFT with Dojo's namespace teardown and complete-checkpoint resume."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import time

DEFAULT_NAMESPACES = {
    "size_ranking": "VisualSteeringSftSize",
    "sidney_visual_acceptance": "VisualSteeringSftAcceptance",
    "sidney_language": "VisualSteeringSftLanguage",
    "sidney_visual": "VisualSteeringSftVisual",
    "sidney_visual_benchmark": "VisualSteeringSftBenchmark",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--receipt-dir", type=Path, required=True)
    parser.add_argument("--config-name", choices=list(DEFAULT_NAMESPACES), default="sidney_visual_acceptance")
    parser.add_argument("--namespace")
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4, 8, 16, 32, 64), default=1)
    parser.add_argument("--global-batch", type=int, choices=(16, 32, 64, 128), default=16)
    parser.add_argument("--legacy-ops", type=Path, default=Path(
        "/data/chenyiteng/results/server-maintenance-20260911/grpo-seed42-half/ops.py"
    ))
    args = parser.parse_args()
    namespace = args.namespace or DEFAULT_NAMESPACES[args.config_name]
    if not namespace.startswith("VisualSteeringSft") or not namespace.replace("_", "").replace("-", "").isalnum():
        parser.error("namespace must be a VisualSteeringSft task namespace")
    args.receipt_dir.mkdir(parents=True, exist_ok=True)
    runtime = args.runtime.resolve()
    sys.path.insert(0, str(runtime))

    spec = importlib.util.spec_from_file_location("accepted_clean_ops", args.legacy_ops)
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)
    ops.NAMESPACE = namespace
    # The accepted helper's explicit address keeps Ray on the shared cluster,
    # including the original Cluster connection fallback path.
    os.environ["RAY_ADDRESS"] = ops.RAY_ADDRESS
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from rlinf.scheduler import Cluster
    from rlinf.runners.sft_runner import SFTRunner
    from checkpoint_state import install_checkpoint_rotation, latest_complete

    with initialize_config_dir(version_base="1.1", config_dir=str(args.config_dir.resolve())):
        cfg = compose(config_name=args.config_name)
    benchmark = args.config_name == "sidney_visual_benchmark"
    overrides = []
    if benchmark:
        assert cfg.runner.max_steps == 4 and cfg.runner.save_interval == -1
        cfg.actor.micro_batch_size = args.microbatch
        cfg.actor.global_batch_size = args.global_batch
        assert args.global_batch % (2 * args.microbatch) == 0
        cfg.actor.benchmark_output_dir = str(args.receipt_dir.resolve() / "benchmark")
        cfg.runner.logger.log_path = str(args.receipt_dir.resolve())
        cfg.runner.logger.experiment_name = "metrics"
        overrides = [
            f"actor.micro_batch_size={cfg.actor.micro_batch_size}",
            f"actor.global_batch_size={cfg.actor.global_batch_size}",
            f"actor.benchmark_output_dir={cfg.actor.benchmark_output_dir}",
            f"runner.logger.log_path={cfg.runner.logger.log_path}",
            "runner.logger.experiment_name=metrics",
        ]
    if args.config_name == "sidney_visual_acceptance":
        assert cfg.runner.max_steps == 2 and cfg.runner.save_interval == 2
    assert str(cfg.cluster.component_placement.actor.placement) == "5,6"
    expected_batch = 16 if args.config_name == "sidney_visual_acceptance" else 32
    assert benchmark or cfg.actor.global_batch_size == expected_batch
    checkpoint_root = Path(cfg.runner.logger.log_path) / cfg.runner.logger.experiment_name / "checkpoints"
    size_run = args.config_name == "size_ranking"
    if size_run:
        complete_dirs = [f.parent for f in checkpoint_root.glob("global_step_*/size_complete.json")]
        resume = max(complete_dirs, key=lambda f: int(f.name[12:]), default=None)
        if cfg.actor.get("size_prompt32_fallback_resume"):
            from size_prompt32_runtime import JOB, complete_checkpoint
            resume=complete_checkpoint(JOB)
            if checkpoint_root.resolve()!=JOB/"checkpoints" or resume!=Path(cfg.actor.size_prompt32_fallback_resume):
                raise ValueError("Prompt-32 fallback checkpoint does not match this job's latest complete weights and optimizer")
    else:
        resume = None if benchmark else latest_complete(checkpoint_root)
    if resume is not None:
        cfg.runner.resume_dir = str(resume)
    OmegaConf.save(cfg, args.receipt_dir / "resolved.yaml", resolve=True)
    if not benchmark and not size_run:
        install_checkpoint_rotation(SFTRunner, checkpoint_root)

    Cluster.NAMESPACE = namespace
    ops.save(args.receipt_dir / "driver-identity.json", {
        **ops.proc(os.getpid()), "namespace": namespace,
        "runtime": str(runtime), "ray_address": ops.RAY_ADDRESS,
        "physical_gpus": [5, 6], "steps": cfg.runner.max_steps,
        "config_name": args.config_name, "resume_dir": str(resume) if resume else None,
    }, exclusive=True)

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    started = time.time()
    outcome = {"namespace": namespace, "started": started, "exit_code": 1, "cleanup_completed": False}
    if size_run:
        entry = Path(__file__).resolve().parent / "size_entry.py"
    else:
        entry = (Path(__file__).resolve().parent / "benchmark_entry.py") if benchmark else runtime / "examples/sft/train_vla_sft.py"
    sys.argv = [str(entry), "--config-path", str(args.config_dir.resolve()),
                "--config-name", args.config_name, *overrides]
    if resume is not None:
        sys.argv.append(f"runner.resume_dir={resume}")
    try:
        if resume is not None and int(resume.name[12:]) >= int(cfg.runner.max_steps):
            outcome["already_complete"] = str(resume)
        else:
            runpy.run_path(str(entry), run_name="__main__")
        outcome["exit_code"] = 0
    except BaseException as exc:
        Cluster._run_failed = True
        outcome["error"] = repr(exc)
        outcome["exit_code"] = int(exc.code) if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 1
        raise
    finally:
        # Finish the already-authorized namespace teardown when an outer
        # queue sends a repeated TERM/INT to this task's process group.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        import ray

        try:
            signal.signal(signal.SIGUSR1, signal.SIG_IGN)
            assert Cluster.NAMESPACE == namespace
            # Same helper and same-job ownership validation used by Dojo.
            ops.cleanup_namespace(namespace, args.receipt_dir / "owned-cleanup.json")
            outcome["cleanup_completed"] = True
        except BaseException as exc:
            Cluster._run_failed = True
            outcome["cleanup_error"] = repr(exc)
            outcome["exit_code"] = 1
            raise
        finally:
            outcome["finished"] = time.time()
            outcome["duration_seconds"] = outcome["finished"] - started
            (args.receipt_dir / "outcome.json").write_text(
                json.dumps(outcome, indent=2) + "\n", encoding="utf-8"
            )
            ray.shutdown()  # Disconnect only this driver; never ray stop.


if __name__ == "__main__":
    main()
