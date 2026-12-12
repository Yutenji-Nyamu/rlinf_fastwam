"""Publish read-only snapshots to the owner's public ModelScope repositories."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import time

OWNER = "yutenjiNyamu"
HUB = "https://www.modelscope.cn"
RELEASE = Path("/data2/chenyiteng/visual-steering-20261203/robotwin50/releases")
B = Path("/data/chenyiteng/deployment-20261202/visual-steering56")
BRANCH = "https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/sidney-pi05-robotwin-inference-backup"


def place(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == source.stat().st_size:
        return
    temp = dest.with_name(dest.name + ".partial")
    try:
        os.link(source, temp)
    except OSError:
        shutil.copyfile(source, temp)
    os.replace(temp, dest)


def digest(path, algorithm="sha256", git=False):
    h = hashlib.new(algorithm)
    if git:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+".partial")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n")
    os.replace(temp,path)


def upload_verify(stage, repo, kind, license_name, message, sample, workers=4):
    import requests
    from modelscope.hub.api import HubApi, ModelScopeConfig
    api = HubApi(endpoint=HUB)
    account = ModelScopeConfig.get_user_info()
    if not account or account[0] != OWNER or not api.get_cookies(cookies_required=False):
        raise RuntimeError("Expected the owner's existing ModelScope publication session")
    api.create_repo(repo, repo_type=kind, visibility="public", license=license_name, exist_ok=True)
    files = {p.relative_to(stage).as_posix():p for p in stage.rglob("*") if p.is_file()}
    if any(p.suffix==".partial" for p in files.values()):
        raise RuntimeError("Incomplete staging file")
    api.upload_folder(repo_id=repo, repo_type=kind, folder_path=str(stage), max_workers=workers, commit_message=message)
    s = requests.Session()
    s.trust_env = False
    url=f"{HUB}/{'models' if kind=='model' else 'datasets'}/{repo}"
    for attempt in range(6):
        if kind == "model":
            data=api.get_model_files(repo, recursive=True, use_cookies=False)
        else:
            meta=s.get(f"{HUB}/api/v1/datasets/{repo}",timeout=45)
            meta.raise_for_status(); ident=meta.json()["Data"]["Id"];data=[]
            for page in range(1,30):
                resp=s.get(f"{HUB}/api/v1/datasets/{ident}/repo/tree",params=dict(Root="/",Revision="master",Recursive="True",PageNumber=page,PageSize=100),timeout=45)
                resp.raise_for_status(); batch=resp.json()["Data"]["Files"];data.extend(batch)
                if len(batch)<100:break
        tree={r["Path"].strip("/"):r for r in data if r.get("Type") not in ("dir","tree")}
        missing=[k for k,v in files.items() if k not in tree or int(tree[k]["Size"])!=v.stat().st_size]
        if not missing:break
        time.sleep(3)
    if missing: raise RuntimeError(f"Public tree incomplete: {missing[:4]}")
    for rel in ("README.md",sample):
        expected=files[rel].read_bytes() if files[rel].stat().st_size<2<<20 else None
        if expected is None: raise ValueError("Pick a lightweight verification sample")
        response=s.get(f"{url}/resolve/master/{rel}",timeout=55);response.raise_for_status()
        if hashlib.sha256(response.content).digest()!=hashlib.sha256(expected).digest():raise ValueError(f"Public content differs: {rel}")
    return dict(repo=repo, url=url, files=len(files), bytes=sum(p.stat().st_size for p in files.values()),
                public_content=["README.md",sample],remote_sha256={k:tree[k].get("Sha256") for k in files if k.endswith(".safetensors")})
