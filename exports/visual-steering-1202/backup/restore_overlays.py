"""Install source-level overrides from the recorded policy environment into a project venv."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

def main():
    arguments=argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--apply", action="store_true", help="write the listed overrides to the current venv")
    arguments.add_argument("--upstream-transformers",type=Path,help="checkout of the pinned public Transformers revision")
    args=arguments.parse_args()
    if sys.prefix == sys.base_prefix:
        raise SystemExit("Use the isolated policy venv for this archive")
    root=Path(__file__).resolve().parents[1]/"environment"
    metadata=json.loads((root/"sources.json").read_text())["transformers"]
    dist=importlib.metadata.distribution("transformers")
    if dist.version != metadata["version"]:
        raise SystemExit(f"Install transformers=={metadata['version']} in this venv")
    differences=[]
    for name,expected in metadata["upstream_files"].items():
        target=Path(dist.locate_file(name))
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest()==expected:
            continue
        differences.append(name)
        if args.apply:
            if not args.upstream_transformers:raise SystemExit("Pass --upstream-transformers with the pinned checkout")
            source=args.upstream_transformers/"src"/name
            if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:raise ValueError(f"Wrong upstream revision for {name}")
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
    for name in metadata["installed_python_overrides"]:
        target=Path(dist.locate_file(name))
        source=root/"installed-patches"/name
        if not target.is_file() or source.read_bytes()!=target.read_bytes():
            differences.append(name)
            if args.apply:
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source,target)
    print(f"{'Applied' if args.apply else 'Would apply'} {len(differences)} recorded Python files")

if __name__=="__main__":
    main()
