"""Materialize existing reviewed labels through the official project renderer on CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from size_pools import OUTPUT, TASK, read, review_files


def build(path):
    row = read(path)
    if row.get("review") != "reviewed" or not row.get("labels_only"):
        return
    root = path.parent
    dest = OUTPUT / "marked-collected" / root.name
    complete = dest / "SAMPLE_COMPLETE.json"
    if complete.exists() and read(complete)["episodes"] == 1:
        return
    command = [sys.executable,"-uB",str(Path(__file__).resolve().parents[1] / "data/robotwin50_pipeline.py"),
               "build","--manifest",str(root/"source_manifest.json"),"--annotations",str(root/"annotations"),
               "--tasks",TASK,"--limit-per-task","1","--output",str(dest),"--resume"]
    dest.parent.mkdir(parents=True,exist_ok=True)
    with (dest.parent/(root.name+".log")).open("a") as log:
        subprocess.run(command, stdout=log,stderr=subprocess.STDOUT,check=True,
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"))
    print(root.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extra-review", type=Path, action="append", default=[])
    files = review_files(p.parse_args().extra_review)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(build, files))
