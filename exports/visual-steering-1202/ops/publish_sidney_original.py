"""Byte-preserving mirror of SidneyXie's multi-task RoboTwin checkpoint."""
from pathlib import Path
import hashlib
import sys
from modelscope_archive import B,OWNER,RELEASE,digest,place,upload_verify,write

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
    (STAGE/"README.md").write_bytes((B/"backup/checkpoint_catalog.md").read_bytes())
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
