"""Build the source-only backup of the actual Sidney RoboTwin inference deployment."""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from modelscope_archive import B, RELEASE, write

BRANCH = "codex/sidney-pi05-robotwin-inference-backup"
URL = "git@github.com:Yutenji-Nyamu/rlinf_fastwam.git"
ROOT = RELEASE / "sidney-inference-git"
RL = Path("/data/chenyiteng/projects/rlinf-shenzhen/worktrees/sidney-pi05-current-rlinf")
SIM = Path("/data/chenyiteng/projects/rlinf-shenzhen/RoboTwin-RLinf-support")
LR = Path("/data/chenyiteng/projects/lerobot-sidney/lerobot-30da8e687a6d")
POLICY = Path("/data/chenyiteng/deployment-20261015/rpent-pi05-g4/pi05-runtime/bin/python")
SIM_PY = Path("/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python")
OBS = Path("/data2/chenyiteng/results/size-ranking-1207/evaluation96/base/formal/A/seed-384000")
REV = "e49e2ab6c11f07511573b67261bd129e88d0a416"
EXT = {".py",".toml",".md",".txt",".yaml",".yml",".json",".sh",".xml",".srdf",".proto",".cfg",".ini",".typed",".cpp",".cu",".c",".h",".hpp",".urdf"}
COMMON = ("LICENSE","NOTICE","pyproject.toml","setup.py","setup.cfg","requirements")
REPOS = {
    "rlinf": (RL,"1d015a2aa03ec8132d8207ba47a2be3dbe1d9591","https://github.com/RLinf/RLinf",("rlinf","examples/embodiment/config/model","toolkits/lerobot/sidney_pi05_parity.py")),
    "rpent": (B/"rpent","b407fa58f449242794a2d12f4162ba4e36b7ddc3","https://github.com/RLinf/RPent",("rpent","robots/robotwin","robots/__init__.py")),
    "robotwin": (SIM,"0008ae6800df9f75fc8de7098bacb01735fd8fd2","https://github.com/RoboTwin-Platform/RoboTwin",("envs","robotwin","script","task_config","description","assets/_download.py","collect_data.sh")),
    "lerobot": (LR,"30da8e687a6dfc617fcd94afc367ac7071c376ce","https://github.com/huggingface/lerobot",("src/lerobot","README.md")),
}


def run(cmd,cwd=None):
    return subprocess.check_output(list(map(str,cmd)),cwd=cwd,text=True).strip()


def copy(src,dst):
    if src.is_symlink():
        if not src.resolve().is_file():
            raise ValueError(f"Missing source for {src.name}")
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_public_files():
    import re
    pattern=re.compile(rb"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|(?:gh[pousr]_|hf_)[A-Za-z0-9]{30,}|ms-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}")
    for file in ROOT.rglob("*"):
        if ".git" in file.parts or not file.is_file():
            continue
        if file.stat().st_size>6*1024**2 or pattern.search(file.read_bytes()):
            raise ValueError(f"Review file before publication: {file.relative_to(ROOT)}")


def prepare():
    records={}
    for name,(src,rev,url,paths) in REPOS.items():
        if run(["git","rev-parse","HEAD"],src)!=rev:
            raise ValueError(f"Unexpected {name} revision")
        selected=(run(["git","ls-files","--",*paths,*COMMON],src).splitlines())
        dirty=run(["git","diff","--name-only","HEAD","--",*paths,*COMMON],src)
        if dirty:raise ValueError(f"Working source differs in {name} at {dirty.splitlines()[:2]}")
        count=0
        for rel in selected:
            f=src/rel
            if f.is_file() and (f.suffix.lower() in EXT or f.name in ("LICENSE","NOTICE")):
                copy(f,ROOT/"vendor"/name/rel);count+=1
        records[name]=dict(upstream=url,revision=rev,files=count)
    robot_license=RELEASE/"modelscope-expert-v011"/"LICENSE"
    if not (ROOT/"vendor/robotwin/LICENSE").is_file():
        copy(robot_license,ROOT/"vendor/robotwin/LICENSE")
    site=Path(run([POLICY,"-c","import openpi;from pathlib import Path;print(Path(openpi.__file__).resolve().parents[1])"]))
    deployed={}
    for pkg in ("openpi","openpi_client"):
        for f in sorted((site/pkg).rglob("*.py")):
            target=ROOT/"vendor/openpi"/f.relative_to(site);copy(f,target)
            deployed[f.relative_to(site).as_posix()]=sha(target)
    copy(next(site.glob("openpi_client-*.dist-info/licenses/LICENSE*")),ROOT/"vendor/openpi/LICENSE")
    records["openpi"]=dict(upstream="https://github.com/Physical-Intelligence/openpi",installed_sources=deployed)
    upstream_rev="dcddb970176382c0fcf4521b0c0e6fc15894dfe0"
    reference=LR.parent/("transformers-"+upstream_rev)/"src"
    sim_site=Path(run([SIM_PY,"-c","from pathlib import Path;import robotwin;print(Path(robotwin.__file__).resolve().parents[1])"]))
    runtime={}
    for f in sorted((sim_site/"robotwin").rglob("*")):
        if f.is_file() and f.suffix.lower() in EXT and "__pycache__" not in f.parts:
            out=ROOT/"vendor/robotwin-runtime"/f.relative_to(sim_site)
            copy(f,out);runtime[f.relative_to(sim_site).as_posix()]=sha(out)
    dist=next(sim_site.glob("rlinf_robotwin_runtime-*.dist-info"))
    licenses=sorted(f for f in dist.rglob("*") if f.is_file() and f.name.upper().startswith("LICENSE"))
    copy(licenses[0] if licenses else robot_license,ROOT/"vendor/robotwin-runtime/LICENSE")
    records["robotwin-runtime"]=dict(upstream="https://github.com/RLinf/RoboTwin",distribution="rlinf-robotwin-runtime",version=dist.name.removesuffix(".dist-info").rsplit("-",1)[1],
                                    files=len(runtime),installed_sources=runtime,assets_repository="TianxingChen/RoboTwin2.0",
                                    assets_revision="c15cc97be71e35244b6605d2d84c187f8565cc4d")
    sim_rl={}
    for f in sorted((sim_site/"rlinf").rglob("*")):
        if f.is_file() and f.suffix.lower() in EXT and "__pycache__" not in f.parts:
            dst=ROOT/"vendor/rlinf-simulator"/f.relative_to(sim_site)
            copy(f,dst);sim_rl[f.relative_to(sim_site).as_posix()]=sha(dst)
    sim_dist=next(sim_site.glob("rlinf-*.dist-info"))
    sim_licenses=sorted(f for f in sim_dist.rglob("*") if f.is_file() and f.name.upper().startswith("LICENSE"))
    copy(sim_licenses[0] if sim_licenses else RL/"LICENSE",ROOT/"vendor/rlinf-simulator/LICENSE")
    records["rlinf-simulator"]=dict(upstream="https://github.com/RLinf/RLinf",version=sim_dist.name.removesuffix(".dist-info").rsplit("-",1)[1],
                                   files=len(sim_rl),installed_sources=sim_rl)
    patches=[]; distributed={}
    if not (reference/"transformers/__init__.py").is_file():raise FileNotFoundError(reference)
    for dist in site.glob("transformers-*.dist-info/RECORD"):
        for rel,signature,_ in csv.reader(io.StringIO(dist.read_text())):
            if not rel.startswith("transformers/") or not rel.endswith(".py") or not signature.startswith("sha256="):continue
            parts=Path(rel).parts
            if "testing" in rel or "dummy_" in rel or len(parts)>2 and parts[1]=="models" and parts[2] not in ("auto","gemma","gemma2","paligemma","siglip"):
                continue
            f=site/rel
            if not f.is_file():continue
            current=base64.urlsafe_b64encode(hashlib.sha256(f.read_bytes()).digest()).decode().rstrip("=")
            if current!=signature.removeprefix("sha256="):
                published=reference/rel
                if published.is_file() and sha(published)==sha(f):
                    distributed[rel]=sha(f)
                else:
                    copy(f,ROOT/"environment/installed-patches"/rel);patches.append(rel)
    overlay=ROOT/"environment/installed-patches"
    for staged in overlay.rglob("*.py"):
        if staged.relative_to(overlay).as_posix() not in patches:
            staged.unlink()
    records["transformers"]=dict(project="https://github.com/huggingface/transformers",version="4.57.6",upstream_revision=upstream_rev,upstream_files=distributed,installed_python_overrides=patches)
    for name,interpreter in (("policy",POLICY),("simulator",SIM_PY)):
        inventory=run([interpreter,"-c","import importlib.metadata as m;print('\\n'.join(sorted(set(x.metadata['Name']+'=='+x.version for x in m.distributions() if x.metadata['Name']))))"])
        (ROOT/f"environment/{name}-packages.txt").write_text(inventory+"\n")
    for name in ("batched_pi05","size_eval_episode","size_policy_service"):
        copy(B/f"inference/{name}.py",ROOT/f"inference/{name}.py")
    copy(B/"training/size_prompts.py",ROOT/"inference/size_prompts.py")
    for rel,dst in (("README.md","README.md"),("RUN.md","environment/RUN.md"),("replay_input.py","tools/replay_input.py"),("restore_overlays.py","tools/restore_overlays.py"),("check_tensor_copy.py","tools/check_tensor_copy.py"),("check_simulator.py","tools/check_simulator.py")):
        copy(B/"backup"/rel,ROOT/dst)
    meta=json.loads((OBS/"initial.json").read_text())
    first=json.loads((OBS/"chunks.jsonl").read_text().splitlines()[0])
    copy(OBS/"input-0000.npz",ROOT/"example/input-0000.npz")
    write(ROOT/"example/reference.json",dict(seed=meta["seed"],instruction=meta["goal"],condition="bare",
          source_revision=REV,noise_seed=first["noise_seed"],snapshot_sha256=sha(ROOT/"example/input-0000.npz"),
          paired_bare_success=72,paired_rpent_success=66,paired_scenes=96))
    write(ROOT/"environment/sources.json",records)
    check_public_files()
    print({k: v.get("files") for k,v in records.items()}, "transformers overrides",patches,flush=True)


def publish():
    check_public_files()
    if not (ROOT/"example/validation.json").is_file():raise ValueError("Missing inference verification")
    def git(*cmd):return run(["git",*cmd],ROOT)
    if not (ROOT/".git").exists():git("init","-b",BRANCH)
    if git("branch","--show-current")!=BRANCH:raise ValueError("Unexpected branch")
    for option in ("core.sshCommand","user.name","user.email"):
        git("config",option,run(["git","config","--get",option],B/"rlinf"))
    if "origin" not in git("remote").splitlines():git("remote","add","origin",URL)
    if git("remote","get-url","origin")!=URL:raise ValueError("Unexpected publication target")
    git("add","--","README.md","vendor","environment","tools","example","inference")
    if git("diff","--cached","--name-only"):
        remote=git("ls-remote","origin","refs/heads/"+BRANCH)
        has_head=subprocess.run(["git","rev-parse","--verify","HEAD"],cwd=ROOT,capture_output=True).returncode==0
        if has_head and not remote and git("rev-list","--count","HEAD")=="1":
            git("commit","--amend","--no-edit")
        else:
            git("commit","-m","Archive SidneyXie multitask RoboTwin policy integration and environment")
    head=git("rev-parse","HEAD")
    git("push","origin",f"HEAD:refs/heads/{BRANCH}")
    if git("ls-remote","origin","refs/heads/"+BRANCH).split()[0]!=head:raise ValueError("Unverified remote")
    tracked=git("ls-files").splitlines()
    receipt=dict(branch=BRANCH,commit=head,files=len(tracked),bytes=sum((ROOT/f).stat().st_size for f in tracked),
                 verification=json.loads((ROOT/"example/validation.json").read_text()),
                 simulator=json.loads((ROOT/"example/simulator.json").read_text()),tensors=json.loads((ROOT/"example/tensors.json").read_text()))
    write(B/"results/sidney-inference-git.json",receipt);print(json.dumps(receipt))


if __name__=="__main__":
    (prepare if sys.argv[1]=="prepare" else publish)()
