"""Byte-preserving mirror of SidneyXie's multi-task RoboTwin checkpoint."""
from pathlib import Path
import hashlib
import sys
from modelscope_archive import B,BRANCH,OWNER,RELEASE,digest,place,upload_verify,write

REV="e49e2ab6c11f07511573b67261bd129e88d0a416"
UPSTREAM="https://huggingface.co/SidneyXie/pi05_robotwin"
REPO=f"{OWNER}/SidneyXie-pi05_robotwin-backup"
ROOT=Path("/data/chenyiteng/models/lerobot/sidney-pi05-robotwin-e49e2ab")
STAGE=RELEASE/"sidney-original-e49e2ab"
WEIGHT_SHA="9a5381c3260fc58fdb4b90d17b93f9090bcbfbcd8e0287f9bf2acea2477a2bc3"


def main():
    records={}
    for f in sorted((ROOT/".cache/huggingface/download").glob("*.metadata")):
        name=f.name.removesuffix(".metadata")
        rev,etag=f.read_text().splitlines()[:2];src=ROOT/name
        if rev!=REV:raise ValueError(f"Wrong source revision for {name}")
        dest={"README.md":"upstream/README.md",".gitattributes":"upstream/gitattributes.txt"}.get(name,name)
        place(src,STAGE/dest)
        placed=STAGE/dest
        sha=digest(placed)
        derived=sha if len(etag)==64 else digest(placed,"sha1",git=True)
        if etag!=derived:raise ValueError(f"Upstream content hash differs for {name}")
        records[name]=dict(path=dest,bytes=placed.stat().st_size,upstream_object=etag,sha256=sha)
    if len(records)!=9 or records["model.safetensors"]["sha256"]!=WEIGHT_SHA:
        raise ValueError("Pinned checkpoint snapshot incomplete")
    write(STAGE/"upstream/files.json",dict(author="SidneyXie",source=UPSTREAM,revision=REV,files=records))
    place(Path("/usr/share/common-licenses/Apache-2.0"),STAGE/"LICENSE")
    (STAGE/"README.md").write_text(f"""---
license: apache-2.0
library_name: lerobot
tags:
- robotics
- pi05
- robotwin
---

# SidneyXie's π0.5 for RoboTwin 2.0 — archive

The original author and publisher is **SidneyXie**. This repository preserves the author's final 50,000-step multi-task model at [{REV}]({UPSTREAM}/tree/{REV}). yutenjiNyamu maintains this backup. Model weights, normalization, processing configs and training config are byte-identical to that revision. The [original author card](upstream/README.md) and [file hashes](upstream/files.json) accompany the release. Apache License 2.0 applies.

The model takes a task instruction, three RGB cameras and 14 joint/gripper values. It predicts 50 absolute joint actions using 10 denoising steps. Original model development and results belong to the upstream author. [Original model and Git repository]({UPSTREAM}) · [Base model](https://huggingface.co/lerobot/pi05_base) · [LeRobot code](https://github.com/huggingface/lerobot) · [OpenPI](https://github.com/Physical-Intelligence/openpi) · [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin).

The root uses the author's LeRobot checkpoint layout. The [RoboTwin inference backup]({BRANCH}) documents the conversion and the environment used by our RLinf integration. The conversion renames tensor keys and exports action/state statistics for OpenPI.

Model weights SHA-256: `{WEIGHT_SHA}`.
""",encoding="utf-8")
    record=upload_verify(STAGE,REPO,"model","Apache License 2.0","Archive SidneyXie's original pi05_robotwin checkpoint and attribution","upstream/files.json")
    seen=record["remote_sha256"].get("model.safetensors")
    if seen and seen!=WEIGHT_SHA:raise ValueError("Public weights checksum differs")
    if not seen:
        import requests
        h=hashlib.sha256()
        with requests.get(record["url"]+"/resolve/master/model.safetensors",timeout=(25,120),stream=True) as response:
            response.raise_for_status()
            for chunk in response.iter_content(8<<20):h.update(chunk)
        if h.hexdigest()!=WEIGHT_SHA:raise ValueError("Downloaded model checksum differs")
    record.update(source=UPSTREAM,revision=REV,upstream_files=len(records),model_sha256=WEIGHT_SHA)
    write(B/"results/sidney-original-modelscope.json",record)
    print(record,flush=True)


if __name__=="__main__":
    main()
