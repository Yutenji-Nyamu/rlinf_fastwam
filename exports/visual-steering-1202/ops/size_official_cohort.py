"""Freeze the first 96 expert-valid official clean scenes and exact training text.

No arguments: ensure EVALUATION/instructions-official96-training-seen-v1.json.
The coordinator uses size_runtime.environment on GPUs 5/6. Workers reuse the
installed VectorEnv configuration builder, then call native setup_demo/play_once
directly: no SubEnv prewalk/reset is allowed to substitute a candidate seed.

Official c3ddfa8 script/eval_policy.py: seed origin L144-148; expert gate
L200-232; same-seed reset and episode-specific language L234-239. Collection's
script/collect_data.py L101-156 also persists successful seeds after this gate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

from size_runtime import AP, B, EVALUATION, OUT, TASK, environment

LABEL = "official96-training-seen-v1"
UPSTREAM = Path("/data/chenyiteng/projects/rlinf-shenzhen/RoboTwin-RLinf-support")
COMMIT = "c3ddfa8b97d5519efa828b075999bd0006778e5e"
SOURCE = f"https://github.com/RoboTwin-Platform/RoboTwin/blob/{COMMIT}"
TERMINAL = {"passed", "expert_failed", "scene_unstable"}


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    # Same encoding as size_eval_episode's existing instruction-manifest check.
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)


def training_records(source_manifest):
    source = next(row for row in read(source_manifest)["sources"] if row["name"] == TASK)
    metadata = Path(source["canonical_root"]) / "meta/episodes.jsonl"
    rows = [json.loads(line) for line in metadata.read_text(encoding="utf8").splitlines() if line.strip()]
    if len(rows) != 50 or len({row["episode_index"] for row in rows}) != 50:
        raise ValueError("Expected the existing 50 distinct canonical training episodes")
    if any(len(row["tasks"]) != 1 for row in rows):
        raise ValueError("Each canonical episode must have its one exact original instruction")
    phrases = {}
    for row in rows:
        phrases.setdefault(row["tasks"][0], []).append(row["episode_index"])
    if len(phrases) != 33:
        raise ValueError(f"Expected 33 exact training sentences, found {len(phrases)}")
    return dict(metadata=str(metadata), metadata_sha256=file_sha(metadata),
                episodes=50, distinct=33, sentences=phrases)


def protocol(args):
    gen = args.upstream / "description/utils/generate_episode_instructions.py"
    templates = args.upstream / f"description/task_instruction/{TASK}.json"
    return dict(protocol=LABEL, task=TASK, setting="demo_clean", count=96,
                official_seed=0, start_seed=100000, official_commit=COMMIT,
                expert_gate="play_once completed AND plan_success AND check_success",
                scene_source=f"{SOURCE}/script/eval_policy.py#L200-L239",
                seed_source=f"{SOURCE}/script/eval_policy.py#L144-L148",
                collect_source=f"{SOURCE}/script/collect_data.py#L101-L156",
                language_source=f"{SOURCE}/description/utils/generate_episode_instructions.py",
                language_choice="uniform over sorted exact training sentences intersected with scene-valid official seen",
                generator=str(gen), generator_sha256=file_sha(gen),
                templates=str(templates), templates_sha256=file_sha(templates),
                training=training_records(args.source_manifest))


def valid_training_language(params, conf):
    """Use the installed official filter/replacer; support its old/new RNG API."""
    spec = importlib.util.spec_from_file_location("cohort_episode_language", conf["generator"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    templates = list(read(conf["templates"])["seen"])
    state = random.getstate()
    random.seed(0)
    rng = random.Random(0)
    try:
        def call(fn, *values):
            return fn(*values, rng) if len(inspect.signature(fn).parameters) > len(values) else fn(*values)
        legal = {call(module.replace_placeholders, text, params): text
                 for text in call(module.filter_instructions, templates, params)}
    finally:
        random.setstate(state)
    return {text: legal[text] for text in sorted(set(legal) & set(conf["training"]["sentences"]))}


def native_configuration(task_name=TASK):
    """Reuse native config resolution without its exception-skipping seed prewalk."""
    from omegaconf import OmegaConf
    from robots.robotwin.env_server import build_env_cfg
    from robotwin.envs.vector_env import VectorEnv

    class ConfigOnly(VectorEnv):
        def _init_envs(self):
            # Parent constructor resolves embodiment/cameras/assets; no scene yet.
            return

    assets = os.environ["ROBOTWIN_ASSETS_PATH"]
    os.environ["ROBOTWIN_ASSETS_ROOT"] = assets
    cfg = build_env_cfg(task_name=task_name, task_config="demo_clean", seed=100000,
                        assets_path=assets, max_episode_steps=1200)
    prepared = ConfigOnly(cfg.task_config, n_envs=1, env_seeds=[100000])
    try:
        args = OmegaConf.to_container(prepared.args, resolve=True)
    finally:
        prepared.env_thread_pool.shutdown(wait=True)
    args.update(eval_mode=True, render_freq=0, save_data=False, need_plan=True)
    args.pop("instruction", None)
    return args


def worker(args):
    import importlib
    from robotwin.envs.utils.create_actor import UnStableError

    conf = read(args.output_dir / "protocol.json")
    native_args = native_configuration()
    module = importlib.import_module(f"robotwin.envs.{TASK}")
    task_type = getattr(module, TASK)
    from robotwin.envs import _base_task, vector_env
    sources = {name: file_sha(path) for name, path in {
        "task": module.__file__, "base_task": _base_task.__file__,
        "vector_env": vector_env.__file__}.items()}
    for seed in args.worker_seeds:
        started = time.monotonic()
        task = task_type()
        row = dict(seed=seed, status="infrastructure_error", attempt=args.attempt_id,
                   protocol_sha256=digest(conf), runtime_sources=sources,
                   setup_demo=False, play_once=False, plan_success=None, check_success=None)
        try:
            # The official evaluator does not run reset()/get_info() before play_once.
            task.setup_demo(now_ep_num=seed, seed=seed, is_test=True, **native_args)
            row["setup_demo"] = True
            row["initial_xyz"] = [getattr(task, f"block{i}").get_pose().p.tolist() for i in range(1, 4)]
            row["initial_quat"] = [getattr(task, f"block{i}").get_pose().q.tolist() for i in range(1, 4)]
            row["initial_arms"] = ["left" if xyz[0] < 0 else "right" for xyz in row["initial_xyz"]]
            info = task.play_once()
            row.update(play_once=True, plan_success=bool(task.plan_success),
                       check_success=bool(task.check_success()))
            row["status"] = "passed" if row["plan_success"] and row["check_success"] else "expert_failed"
            if row["status"] == "passed":
                params = {key: str(value) for key, value in info["info"].items()}
                if [params[key] for key in ("{a}", "{b}", "{c}")] != row["initial_arms"]:
                    raise ValueError("Native returned arm bindings disagree with the initial blocks")
                legal = valid_training_language(params, conf)
                if not legal:
                    raise ValueError("No exact training sentence is legal for this passed scene")
                row.update(episode_info=params, valid_training_sentences=legal,
                           final_xyz=[getattr(task, f"block{i}").get_pose().p.tolist() for i in range(1, 4)])
        except UnStableError as exc:
            row.update(status="scene_unstable", error_type=type(exc).__name__, error=str(exc))
        except Exception as exc:
            row.update(status="infrastructure_error", error_type=type(exc).__name__,
                       error=str(exc), traceback=traceback.format_exc())
        finally:
            try:
                task.close_env(clear_cache=True)
            except Exception as exc:
                row["cleanup_error"] = f"{type(exc).__name__}: {exc}"
            row["seconds"] = time.monotonic() - started
            save(args.output_dir / "attempts" / f"seed-{seed}" / f"{args.attempt_id}.json", row)
            save(args.output_dir / "candidates" / f"seed-{seed}.json", row)
            print(json.dumps({key: row[key] for key in ("seed", "status", "seconds")}), flush=True)
        if row["status"] == "infrastructure_error":
            return 1
    return 0


def contiguous_selection(rows, count=96, start=100000):
    """A missing/infra seed is a hole, never a rejected scene or a free skip."""
    selected, rejected = [], []
    seed = start
    while len(selected) < count:
        row = rows.get(seed)
        if not row or row["status"] not in TERMINAL:
            return selected, rejected, seed
        if row["status"] == "passed":
            if not (row["play_once"] and row["plan_success"] and row["check_success"]):
                raise ValueError(f"Invalid passed expert receipt for seed {seed}")
            selected.append(row)
        else:
            rejected.append(dict(seed=seed, status=row["status"], plan_success=row.get("plan_success"),
                                 check_success=row.get("check_success"), error_type=row.get("error_type")))
        seed += 1
    return selected, rejected, None


def load_rows(folder, conf):
    rows = {}
    for path in (folder / "candidates").glob("seed-*.json"):
        row = read(path)
        if row["protocol_sha256"] != digest(conf):
            raise ValueError(f"Candidate from a different protocol: {path}")
        rows[int(row["seed"])] = row
    return rows


def freeze_manifest(selected, rejected, conf, path):
    by_seed = {}
    sources = {digest(row["runtime_sources"]) for row in selected}
    if len(sources) != 1:
        raise ValueError("Selected expert receipts must use identical native source versions")
    for row in selected:
        seed = row["seed"]
        legal = row["valid_training_sentences"]
        text = random.Random(f"{LABEL}/{seed}").choice(sorted(legal))
        by_seed[str(seed)] = dict(text=text, template=legal[text], arms=row["initial_arms"],
            training_episodes=conf["training"]["sentences"][text], legal_training_count=len(legal),
            initial_xyz=row["initial_xyz"], initial_quat=row["initial_quat"],
            episode_info=row["episode_info"], expert=dict(play_once=True, plan_success=True, check_success=True),
            receipt_sha256=digest(row))
    data = dict(protocol=LABEL, task=TASK, setting="demo_clean", split="seen", count=len(selected),
                seeds=[row["seed"] for row in selected], rejected=rejected, by_seed=by_seed,
                sha256=digest(by_seed), protocol_sha256=digest(conf),
                training=conf["training"], official_commit=COMMIT,
                runtime_sources=selected[0]["runtime_sources"],
                source=dict(seed=conf["seed_source"], gate=conf["scene_source"], language=conf["language_source"]))
    if path.exists() and read(path) != data:
        raise ValueError("A different frozen cohort already exists; do not overwrite paired evaluation")
    save(path, data)
    return data


def launch_batch(card, seeds, args, conf):
    attempt = f"{time.time_ns()}-g{card}"
    log = args.output_dir / "logs" / f"{attempt}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [AP, "-uB", str(Path(__file__).resolve()), "--output-dir", str(args.output_dir),
           "--worker-seeds", *map(str, seeds), "--attempt-id", attempt]
    started = time.monotonic()
    with log.open("x") as stream:
        try:
            result = subprocess.run(cmd, cwd=B / "rpent", env=environment(card), stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=args.timeout)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    # Preserve actual receipts already completed before a child error or signal.
    for seed in seeds:
        evidence = args.output_dir / "attempts" / f"seed-{seed}" / f"{attempt}.json"
        if not evidence.exists():
            row = dict(seed=seed, status="infrastructure_error", attempt=attempt,
                       protocol_sha256=digest(conf), error_type="WorkerInterrupted", returncode=code,
                       log=str(log), seconds=time.monotonic() - started)
            save(evidence, row)
            save(args.output_dir / "candidates" / f"seed-{seed}.json", row)
    return dict(card=card, seeds=seeds, returncode=code, log=str(log))


def ensure(args):
    conf = protocol(args)
    config_file = args.output_dir / "protocol.json"
    if config_file.exists() and read(config_file) != conf:
        raise ValueError("Training text or source changed since cohort preparation")
    save(config_file, conf)
    if args.manifest.exists():
        frozen = read(args.manifest)
        if (frozen["sha256"] != digest(frozen["by_seed"]) or frozen["protocol_sha256"] != digest(conf)
                or len(frozen["seeds"]) != 96 or set(map(str, frozen["seeds"])) != set(frozen["by_seed"])):
            raise ValueError("Frozen official cohort is inconsistent")
        print(json.dumps(dict(status="frozen", path=str(args.manifest), sha256=frozen["sha256"])))
        return 0
    slots = [card for card in args.cards for _ in range(args.workers_per_card)]
    retries = Counter()
    while True:
        rows = load_rows(args.output_dir, conf)
        selected, rejected, hole = contiguous_selection(rows)
        if hole is None:
            frozen = freeze_manifest(selected, rejected, conf, args.manifest)
            print(json.dumps(dict(status="frozen", path=str(args.manifest), count=96,
                                  rejected=len(rejected), sha256=frozen["sha256"])), flush=True)
            return 0
        if args.finalize_only:
            print(json.dumps(dict(status="incomplete", passed=len(selected), first_unresolved=hole)))
            return 2
        if args.probe_seeds:
            pending = [seed for seed in args.probe_seeds if seed not in rows or rows[seed]["status"] not in TERMINAL]
        else:
            needed = conf["count"] - len(selected)
            stop = hole + min(needed, len(slots) * args.seeds_per_worker)
            pending = [seed for seed in range(hole, stop) if seed not in rows or rows[seed]["status"] not in TERMINAL]
        if not pending:
            print(json.dumps(dict(status="probe_complete", results={seed: rows[seed]["status"] for seed in args.probe_seeds})))
            return 0
        if any(retries[seed] >= args.infrastructure_attempts for seed in pending):
            print(json.dumps(dict(status="infrastructure_error", unresolved=pending, output=str(args.output_dir))), flush=True)
            return 2
        for seed in pending:
            retries[seed] += 1
        chunks = [pending[i::len(slots)] for i in range(len(slots))]
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            futures = [pool.submit(launch_batch, card, seeds, args, conf) for card, seeds in zip(slots, chunks) if seeds]
            for future in futures:
                print(json.dumps(future.result()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EVALUATION / LABEL)
    parser.add_argument("--manifest", type=Path, default=EVALUATION / f"instructions-{LABEL}.json")
    parser.add_argument("--source-manifest", type=Path, default=OUT / "marked/source_manifest.json")
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--cards", nargs="+", type=int, choices=(5, 6), default=[5, 6])
    parser.add_argument("--workers-per-card", type=int, default=1)
    parser.add_argument("--seeds-per-worker", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=900, help="Seconds per worker batch")
    parser.add_argument("--infrastructure-attempts", type=int, default=2)
    parser.add_argument("--probe-seeds", nargs="+", type=int)
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--worker-seeds", nargs="+", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--attempt-id", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.workers_per_card, args.seeds_per_worker, args.infrastructure_attempts) < 1 or args.timeout <= 0:
        parser.error("Worker, batch, attempt counts and timeout must be positive")
    if args.worker_seeds:
        return worker(args)
    return ensure(args)


if __name__ == "__main__":
    raise SystemExit(main())
