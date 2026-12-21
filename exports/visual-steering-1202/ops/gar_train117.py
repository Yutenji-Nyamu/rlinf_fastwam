"""Train one autonomous drawer AE, choose by rollout, then add GAR constraints."""
import os
from pathlib import Path
import subprocess
import sys
import time
from omegaconf import OmegaConf, open_dict

import cabinet_stages as cs
from gar_storage118 import candidates as candidate_steps, seal
from cabinet_stages import B, FAST, TR, TASK, q, read, save, raw_manifest, raw_root

ROOT = cs.ROOT / "gar117"
KEEP = {"raw": (50000, 46000, 30000), "guided": (50000, 45000, 30000)}
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join([str(TR), str(B / "rlinf")]),
           JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
           RLINF_CODE_WORKING_DIR=str(B / "rlinf"), RLINF_PATH_ENV_MERGE_MODE="override")


def build(stage, parent=None):
    assert (stage == "guided") == (parent is not None)
    job = FAST / ("gar117-" + stage)
    # Both stages read the same frozen fast-disk copy. Keep the original
    # provenance in recipe.json, including on resume from the old trainer.
    source = read(FAST / "gar117-raw/recipe.json")["template"] if (FAST / "gar117-raw/recipe.json").exists() else str(
        sorted((q.OUT / "training/action-expert-raw/launches").glob("*/size_ranking.yaml"))[-1])
    template = ROOT / "size_ranking.yaml"
    if not template.is_file():
        ROOT.mkdir(exist_ok=True)
        template.write_bytes(Path(source).read_bytes())
    cfg = OmegaConf.load(template)
    a = cfg.actor
    assert a.model.openpi.train_expert_only and not a.get("prompt_length", 0)
    assert a.global_batch_size == 32 and a.micro_batch_size == 16
    assert a.model.model_path == str(q.BASE) and a.model.num_action_chunks == 50
    assert a.optim.lr == 2.5e-5 and a.optim.total_training_steps == 30000
    assert a.size_shared_vision and a.size_vision_cache_gib == 144 and not a.size_async_checkpoint
    assert cfg.cluster.component_placement.actor.placement == "5,6"
    pool = raw_manifest(TASK)
    assert pool == read(cs.JOB / "windows.json")
    cfg.runner.logger.log_path = str(FAST)
    cfg.runner.logger.experiment_name = job.name
    cfg.runner.max_steps = max(KEEP[stage])
    cfg.runner.resume_dir = None
    cfg.runner.save_interval = 500
    cfg.data.train_data_paths = str(raw_root(TASK))
    cfg.data.size_manifest = str(cs.JOB / "windows.json")
    with open_dict(cfg.data):
        cfg.data.size_task = TASK
        cfg.data.size_guided = False  # Legacy visual-dot augmentation stays off.
        cfg.data.size_phase_clip = True  # Pass real lengths to both loss functions.
    a.group_name = "GAR117" + stage
    with open_dict(a):
        a.gar_parent = str(parent) if parent else None
        a.gar_keep = list(KEEP[stage])
        a.pop("size_shared_vision_key", None)  # Derive identity from actual drawer images + frozen tower.
    if parent:
        a.fsdp_config.wrap_policy.no_split_names.append("gar_mask_proj")
    return job, cfg, source


def production(cfg, stage):
    """Only the two formal GAR stages. Speed probes retain the baseline recipe."""
    a = cfg.actor
    with open_dict(a):
        a.gar_compact125 = True
        a.gar_prefix125 = "cache_full"
        a.gar_parallel_gather126 = False
        a.size_retained_layers = [2, 5, 8, 11, 14, 17, 1, 4, 7, 10, 13, 16]


def entry(run, use_prefix=False):
    # Keep the stable runner, resume rules and namespace cleanup intact. Only
    # this launch directory imports the GAR subclass in place of SizeWorker.
    driver = run / "acceptance_driver.py"
    driver.write_bytes((TR / driver.name).read_bytes())
    src = (TR / "size_entry.py").read_text()
    old = "from size_worker import SizeWorker"
    assert src.count(old) == 1
    selected = ("from gar_prefix125 import GarWorker125 as SizeWorker" if use_prefix else
                "from gar_worker117 import GarWorker as SizeWorker")
    (run / "size_entry.py").write_text(src.replace(old, selected))
    return driver


def fit(stage, parent=None):
    job, cfg, source = build(stage, parent)
    production(cfg, stage)
    final = job / f"checkpoints/global_step_{cfg.runner.max_steps}/size_complete.json"
    recipe = dict(stage=stage, parent=cfg.actor.gar_parent, base=cfg.actor.size_original_model, template=str(source),
                  steps=cfg.runner.max_steps, save=cfg.runner.save_interval, candidates=list(KEEP[stage]),
                  data=cfg.data.size_manifest, task=TASK, batch=32, micro=16, horizon=50,
                  optimizer=OmegaConf.to_container(cfg.actor.optim), known="probabilities116" if parent else "none")
    if parent:
        recipe["retained"] = recipe.pop("candidates")
        recipe["candidates"] = [50000, "lowest_distinct_500", 45000]
    file = job / "recipe.json"
    if file.exists() and read(file) != recipe:
        raise ValueError("GAR recipe or selected parent changed")
    save(file, recipe)
    if not final.exists():
        run = job / "launches" / str(time.time_ns())
        run.mkdir(parents=True)
        OmegaConf.save(cfg, run / "size_ranking.yaml")
        cmd = [q.PY, "-Bu", str(entry(run, bool(cfg.actor.get('gar_prefix125')))), "--config-dir", str(run), "--config-name", "size_ranking",
               "--runtime", str(B / "rlinf"), "--receipt-dir", str(run), "--namespace", "VisualSteeringSftGAR117"]
        q.status("gar_training", task=TASK, phase=stage, directory=str(job), target=cfg.runner.max_steps,
                 cards=[5, 6], parent=cfg.actor.gar_parent)
        print(time.ctime(), cmd, flush=True)
        with (run / "driver.log").open("ab") as stream:
            subprocess.run(cmd, env=ENV, cwd=B, stdout=stream, stderr=subprocess.STDOUT, check=True)
    steps = candidate_steps(job)
    candidates = [job / f"checkpoints/global_step_{s}" for s in steps]
    for ckpt, step in zip(candidates, steps):
        assert read(ckpt / "size_policy.json")["step"] == step
        assert (ckpt / "actor/model_state_dict/full_weights.pt").stat().st_size > 0
        assert read(ckpt / "size_policy.json")["gar_guided"] == bool(parent)
    return candidates


def select(stage, candidates):
    output = ROOT / (stage + "-selection")
    result = output / "selected.json"
    guided = stage == "guided"
    if not result.exists() or (guided and not (output / "matrix.json").is_file()):
        q.status("gar_evaluation", task=TASK, phase=stage, cards=[5, 6],
                 candidates=[int(p.name[12:]) for p in candidates], budgets=list(range(5)) if guided else [0])
        runner = "gar_matrix119.py" if guided else "gar_eval117.py"
        cmd = [q.PY, "-Bu", str(q.OPS / runner), "select", "--output", str(output)]
        fast = ROOT / "native141"
        if guided and (fast / "accepted.json").is_file() and os.getenv("GAR_FRESH_DISPLAY") != "1":
            cmd = [q.PY, "-Bu", str(fast / "matrix141.py"), "select", "--ops", str(q.OPS),
                   "--output", str(output)]
        subprocess.run(cmd + list(map(str, candidates)), env=ENV, cwd=B, check=True)
    selected = read(result)
    print(stage, "autonomous", selected["success"], selected["checkpoint"], flush=True)
    path = Path(selected["checkpoint"])
    assert path in candidates
    return path


def check():
    import numpy as np
    from gar_worker117 import priority_table, targets, probabilities
    job, cfg, _ = build("raw")
    other, guided, _ = build("guided", job / "checkpoints/global_step_46000")
    table = priority_table(read(Path(cfg.data.size_manifest)))
    available = (table[:, :, [0, 7, 6, 13]] <= 4).sum((1, 2))
    frames = read(Path(cfg.data.size_manifest))["raw"]
    counts = np.mean([np.bincount(available[r["offset"]:r["offset"] + r["spans"][0][1]], minlength=5)
                      / r["spans"][0][1] for r in frames], 0)
    actual = np.bincount(np.minimum.outer(np.arange(5), np.arange(5)).ravel(),
                         weights=np.outer(counts, probabilities()).ravel())
    for rank in (0, 1):
        keys = np.arange(rank, 13460, 2)
        m = targets(table, keys, cfg.actor.seed, rank, 500)
        assert np.array_equal(m, targets(table, keys, cfg.actor.seed, rank, 500))
        assert (~m[:, 0, :]).any(1).all()
    print(dict(steps=KEEP, raw=str(job), guided=str(other), counts=counts.tolist(),
               probability=actual.tolist(), samples=len(table), retained=list(guided.actor.size_retained_layers)))


def run():
    probe = ROOT / "layers123"
    if (probe / "request.json").exists() and not (probe / "started.json").exists():
        try:
            from gar_speed123 import before_resume
            before_resume()
        except Exception as exc:
            print("Isolated timing experiment stopped", repr(exc), flush=True)
    parent = select("raw", fit("raw"))
    seal(parent.parents[1], parent)
    guided = fit("guided", parent)
    zero_best = select("guided", guided)
    from size_runtime import setting, environment
    q.status("gar_conditioned_probe", task=TASK, phase="guided", cards=[5], checkpoint=str(zero_best))
    subprocess.run([setting("--pi05-python"), "-Bu", str(q.OPS / "gar_conditioned117.py"),
                    "--checkpoint", str(zero_best), "--output", str(ROOT / "conditioned.json"),
                    "--device", "cuda:0", "--root", str(raw_root(TASK))],
                   cwd=B, env=dict(environment(5), HF_HUB_OFFLINE="1"), check=True)
    matrix = ROOT / "guided-selection/matrix.json"
    assert read(matrix)["total_episodes"] == 3 * 5 * 192
    save(ROOT / "finished.json", dict(raw=str(parent), zero_guidance=str(zero_best),
                                     guided_matrix=str(matrix), time=time.time()))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["check"], ["run"]):
        raise SystemExit("gar_train117.py check|run")
    (check if sys.argv[1] == "check" else run)()
