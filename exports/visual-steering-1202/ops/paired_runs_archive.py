"""Archive immutable drawer and size-sorting runs without republishing deployment state."""
from pathlib import Path
import hashlib, json, os, re, shutil, time, zipfile
import requests
from modelscope_archive import B,HUB,OWNER,RELEASE,digest,write

Q=B/"size-ranking-1207"
Z=Q/"cabinet-priority"
OUT=RELEASE.parents[2]/"results/size-ranking-1207"
EV=OUT/"evaluation96"
RECORD=RELEASE/"paired-runs-261214"
STAGE=Path(os.environ.get("PAIRED_STAGE",str(RECORD)))
STAGE.mkdir(mode=0o700,parents=True,exist_ok=True)
assert not STAGE.is_symlink() and STAGE.stat().st_uid==os.getuid()
DATA=OWNER+"/RoboTwin-pi05-Evaluations-261214"
OLD=OWNER+"/SidneyXie-pi05_robotwin-backup"
GIT="https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202"
ROOTS={"drawer":B.parents[1]/"models/cabinet-clean-192","sorting":OUT/"training"}
CUT=33500
def read(p):
    return json.loads(p.read_bytes())
def jobs():
    for key,d in ROOTS.items():
        for j in sorted(d.iterdir()):
            if not j.name.startswith('.') and j.is_dir() and ((j/'checkpoints').exists() or (j/'recipe.json').is_file()):
                yield key,j
def checkpoints(j):
    return sorted((int(f.parent.name[12:]),f.parent) for f in j.glob("checkpoints/global_step_*/size_complete.json")
                  if j.name!="slot2-regrasp-256-adamw" or int(f.parent.name[12:])<=CUT)
def evaluations():
    for f in sorted(EV.glob("*/formal/*/summary.json")):
        if f.parent.name not in ("A","B"):continue
        name=f.parts[-4]
        if "regrasp50k" in name:continue
        yield name+"-"+f.parent.name,f.parent,read(f)
def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items() if not re.search(r'(?i)^(?:password|token|api_key|host|ip|secret|endpoint|auth|cookie)$',k)}
    if isinstance(x,list):return list(map(clean,x))
    if isinstance(x,str):
        for src,repl in [(B,"$PROJECT"),(OUT,"$RESULTS"),(ROOTS["drawer"],"$DRAWER"),(B.parents[1],"$FAST"),(RELEASE.parents[2],"$DISK"),(Path.home(),"$HOME")]:
            x=x.replace(str(src),repl)
        return x
    return x
def check(data):
    if os.fsencode(Path.home().name) in data or re.search(rb'(?i)(?:/home/|/data2?/[a-z][a-z0-9_-]{2,}/|-----BEGIN [A-Z ]*PRIVATE KEY|bearer [a-z0-9._-]{16}|(?<![a-z0-9])sk-[a-z0-9_-]{30}|(?:api_key|password|access_token)\s*[=:]\s*[^ ]+)',data):
        raise ValueError("Unreviewed private metadata")
    return data
def encode(data):
    return check((json.dumps(clean(data),ensure_ascii=False,separators=(",",":"))+"\n").encode())
def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(encode(obj))
def remote(repo,kind):
    s=requests.Session()
    s.trust_env=False
    def fetch(url,params=None):
        response=s.get(HUB+"/api/v1/"+url,params=params,timeout=55,headers={"Cache-Control":"no-cache"})
        response.raise_for_status()
        return response.json()["Data"]
    files=[]
    if kind=="model":
        files=fetch(f"models/{repo}/repo/files",dict(Revision="master",Recursive="true"))["Files"]
    else:
        ident=fetch(f"datasets/{repo}")["Id"]
        for page in range(1,200):
            block=fetch(f"datasets/{ident}/repo/tree",dict(Root="/",Revision="master",Recursive="True",PageNumber=page,PageSize=100))["Files"]
            files.extend(block)
            if len(block)<100:break
    return {f["Path"].strip("/"):f for f in files if f.get('Type')not in ('dir','tree')}
def publish(part,kind="dataset",workers=12):
    import fcntl
    lock=(STAGE/(kind+".lock")).open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    return _upload(part,kind,workers)
def _upload(part,kind,workers):
    from modelscope.hub.api import HubApi,ModelScopeConfig
    if kind!="dataset" or part not in {"drawer-evals","sorting-evals","legacy-evals","dev-evals",
                                       "eval-index","reports","supplement-evals","attempts","catalogue-update"}:
        raise ValueError("Only experiment data and reports belong in this archive")
    repo=DATA
    assert ModelScopeConfig.get_user_info()[0]==OWNER
    root=STAGE/part
    paths={p.relative_to(root).as_posix():p for p in root.rglob("*")if p.is_file()}
    assert paths and not any(p.is_symlink() or p.suffix in (".partial",".log",".pt",".pth",".ckpt",".safetensors",".bin")for p in paths.values())
    hashes={k:dict(bytes=f.stat().st_size,sha256=digest(f)) for k,f in paths.items()}
    print("READY",part,len(hashes),sum(d["bytes"] for d in hashes.values()),flush=True)
    api=HubApi(endpoint=HUB)
    api.create_repo(repo,repo_type=kind,visibility="public",license="mit",exist_ok=True)
    for attempt in range(4):
        try:
            try:prior=remote(repo,kind)
            except requests.HTTPError as exc:
                if exc.response.status_code!=404:raise
                prior={}
            todo=[k for k,v in hashes.items() if prior.get(k,{}).get("Sha256")!=v["sha256"]]
            if todo:
                api.upload_folder(repo_id=repo,repo_type=kind,folder_path=str(root),max_workers=workers,
                     commit_message="Archive verified RoboTwin "+part+" for reproducibility")
            for i in range(5):
                tree=remote(repo,kind)
                diff=[k for k,v in hashes.items() if tree.get(k,{}).get("Sha256")!=v['sha256'] or int(tree[k]['Size'])!=v['bytes']]
                if not diff:break
                time.sleep(4)
            if diff:raise RuntimeError("Public tree mismatch: "+repr(diff[:4]))
            write(RECORD/"receipts"/(part+".json"),dict(repo=repo,verified=hashes))
            print("VERIFIED",part,len(paths),flush=True)
            return
        except Exception as e:
            print("RETRY",attempt,type(e).__name__,flush=True)
            if attempt==3:raise
            time.sleep(8*(attempt+1))
