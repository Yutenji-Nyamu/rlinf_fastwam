"""Run a size-ranking component on its assigned physical card using the saved runtime."""
import json
import os
from pathlib import Path
import sys

B = Path("/data/chenyiteng/deployment-20261202/visual-steering56")
OUT = Path("/data2/chenyiteng/results/size-ranking-1207")
EVALUATION = OUT / "evaluation96"
AP = "/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python"
TASK = "blocks_ranking_size"
SEEN_PROTOCOL = "-clean-seen-v2"
LANGUAGE_BANK = EVALUATION / "instructions-clean-seen-v2.json"
def seen_label(name):
    return name + SEEN_PROTOCOL
TEACHER_VERSION = "official-displaced-lift-v3.4"
SFT_STEPS = 10000  # Historical guidance budget. Guidance launch awaits a separate decision.
SORTING_STEPS = 30_000
FULL_SAVE_INTERVAL = 500
PROMPT_SAVE_INTERVAL = 100
TEMPLATE = B / "inference/agent_monitor_smoke_argv.json"


def setting(key):
    argv = json.loads(TEMPLATE.read_text())
    return argv[argv.index(key) + 1]


def environment(card):
    if card not in (5, 6):
        raise ValueError("Expected physical GPU 5 or 6")
    env = {**os.environ, **json.loads((B / "inference-environment.json").read_text())}
    # Use RoboTwin's SAPIEN build on both cards. Only the per-GPU Vulkan marker/profile differ.
    scope = B/"graphics-scope"
    manifest = scope/"scope.json"
    if card == 6:
        import tempfile
        conf=json.loads(manifest.read_text())
        physical=json.loads(Path("/data/chenyiteng/deployment-20261005/dojo-rlt-per-card-v1/scope-gpu6/scope.json").read_text())
        for key in ("physical_gpu","gpu_uuid","minor","mask","marker_path","marker_sha256","profile_path","profile_sha256"):
            conf[key]=physical[key]
        conf["token"]="size-ranking-g6-1207"
        manifest=B/"size-ranking-1207/scope-g6.json"
        if not manifest.exists():
            with tempfile.NamedTemporaryFile(mode="w",dir=manifest.parent,delete=False) as f:
                json.dump(conf,f)
            os.replace(f.name,manifest)
        if json.loads(manifest.read_text())!=conf:
            raise RuntimeError("Size ranking GPU6 scope changed")
    conf=json.loads(manifest.read_text())
    env.update(CUDA_VISIBLE_DEVICES=str(card), LD_PRELOAD=conf["marker_path"],
               RLINF_OPENDW_GPU_SCOPE_MANIFEST=str(manifest),
               PYTHONPATH=os.pathsep.join(map(str,[scope/"bootstrap",B/"rpent",B/"inference",B/"training"])),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               RPENT_CAPTURE_CAMERAS="policy3", RPENT_RAY_SPP="32", RPENT_LAZY_CUROBO="1",
               PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    for key in ("RPENT_RECOVERY_RECORD_DIR","RPENT_PI05_INPUT_RECORD_DIR","RPENT_TEACHER_DIAGNOSTICS"):
        env.pop(key, None)
    return env


def policy_command(args):
    # New drawer evaluations keep identical compute width inside each prompt route.
    # Historical runs can explicitly select their original dynamic packing.
    cmd=[setting("--pi05-python"),"-uB"]
    if "--metrics" in args:
        output=Path(args[args.index("--metrics")+1]).parent
        if output.parent.parent.name.endswith("-cabinet-train-origin192-v1") and output.name=="A":
            mode=os.environ.get("CABINET_BATCH_MODE","fixed16")
            if mode not in ("fixed16","dynamic"):raise ValueError(mode)
            if mode=="fixed16":
                args=list(args)
                args[args.index("--max-batch")+1]="16"
                return cmd+[str(B/"ops/cabinet_policy73.py"),"serve","normal",*args]
    return cmd+[str(B/"inference/size_policy_service.py"),*args]


if __name__ == "__main__":
    card, kind, *args = sys.argv[1:]
    from size_queue_handoff import retiring_parent
    if retiring_parent():
        # The active wave can finish. Decline the retiring owner's next service or episode.
        raise SystemExit(75)
    if kind=="policy":
        cmd = policy_command(args)
    elif kind=="episode":
        # The SSH login soft limit is 1024. Concurrent SAPIEN scenes each open
        # their own render assets and sockets; lift only this worker's soft limit.
        import resource
        soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
        requested=8192 if hard==resource.RLIM_INFINITY else min(8192,hard)
        if soft!=resource.RLIM_INFINITY and soft<requested:
            resource.setrlimit(resource.RLIMIT_NOFILE,(requested,hard))
        cmd = [AP,"-uB",str(B/"inference/size_eval_episode.py"),*args]
    else:
        raise ValueError(kind)
    os.chdir(B/"rpent")
    os.execve(cmd[0], cmd, environment(int(card)))
