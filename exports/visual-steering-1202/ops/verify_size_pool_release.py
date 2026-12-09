"""Verify the public ModelScope pool archive against local SHA-256 and sample ranges."""
import hashlib
import json
import os
from pathlib import Path

import requests


def verify(stage, repo, hub="https://www.modelscope.cn"):
    session=requests.Session()
    session.trust_env=False
    url=f"{hub}/datasets/{repo}"
    meta=session.get(f"{hub}/api/v1/datasets/{repo}",timeout=35)
    meta.raise_for_status()
    dataset=meta.json()["Data"]["Id"]
    public={}
    for number in range(1,30):
        resp=session.get(f"{hub}/api/v1/datasets/{dataset}/repo/tree",
                         params=dict(Root="/",Revision="master",Recursive="True",PageNumber=number,PageSize=100),timeout=35)
        resp.raise_for_status()
        entries=resp.json()["Data"]["Files"]
        public.update((p["Path"].strip("/"),p) for p in entries if p.get("Type") not in ("dir","tree"))
        if len(entries)<100:
            break
    def link(name):
        return f"{url}/resolve/master/{name}"
    sums=(stage/"SHA256SUMS").read_bytes()
    actual=session.get(link("SHA256SUMS"),timeout=50)
    actual.raise_for_status()
    if actual.content!=sums:
        raise ValueError("Public checksum manifest differs")
    matches=0
    rows=[]
    for line in sums.decode().splitlines():
        sha,name=line.split("  ",1)
        row=public[name]
        local=stage/name
        if int(row["Size"])!=local.stat().st_size:
            raise ValueError(f"Size differs for {name}")
        if name.endswith(".zip"):
            rows.append(name)
            remote=row.get("Sha256")
            if remote:
                if remote.lower()!=sha:raise ValueError(f"Public LFS checksum differs for {name}")
                matches+=1
    checks=[]
    for pool in ("marked","recovery"):
        name=min((n for n in rows if n.startswith(pool+"/")),key=lambda n:(stage/n).stat().st_size)
        with session.get(link(name),headers={"Range":"bytes=0-65535","Accept-Encoding":"identity"},stream=True,timeout=50) as r:
            r.raise_for_status()
            prefix=next(r.iter_content(65536))
        with (stage/name).open("rb") as f:
            if len(prefix)!=65536 or prefix!=f.read(65536):
                raise ValueError(f"Published archive header differs for {name}")
        checks.append(dict(file=name,range_bytes=len(prefix),range_sha256=hashlib.sha256(prefix).hexdigest()))
    return dict(repo=repo,url=url,listed=len(public),archives=len(rows),lfs_matching_sha256=matches,
                anonymous_checksum_manifest=True,public_zip_ranges=checks)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("stage",type=Path);p.add_argument("repo");p.add_argument("output",type=Path)
    args=p.parse_args()
    result=verify(args.stage,args.repo)
    temp=args.output.with_suffix(".partial")
    temp.write_text(json.dumps(result,indent=2));os.replace(temp,args.output)
    print(json.dumps(result))
