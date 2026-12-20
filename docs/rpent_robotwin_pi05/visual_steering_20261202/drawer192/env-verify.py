"""Compare one or more drawer runtime roots against the 27k evaluation host."""
import argparse
import glob
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(roots, source, assets):
    bad = 0
    for kind, root in roots.items():
        if root is None:
            continue
        files = assets["sha256"] if kind == "assets" else source["sha256"][kind]
        count = 0
        for rel, expected in files.items():
            target = root / rel
            if not target.is_file() or digest(target) != expected:
                print(kind, "missing or changed:", rel)
                bad += 1
            else:
                count += 1
        print(kind, "sha256", count, "/", len(files))
        if kind != "assets":
            continue
        errors = 0
        for model, ids in assets["model_id_order"].items():
            pattern = root / "assets" / "objects" / model / "model_data*.json"
            names = glob.glob(str(pattern))
            found = []
            for name in names:
                try:
                    found.append(int(Path(name).stem.removeprefix("model_data")))
                except ValueError:
                    pass
            if found != ids:
                print(model, "reference", ids, "detected", found)
                errors += 1
        print("object list order", len(assets["model_id_order"]) - errors, "/", len(assets["model_id_order"]))
        bad += errors
    return int(bad > 0)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    source = json.loads((here / "env-check.json").read_bytes())
    assets = json.loads((here / "env-assets.json").read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    for key in [*source["sha256"], "assets"]:
        parser.add_argument("--" + key, type=Path, dest=key)
    roots = vars(parser.parse_args())
    if not any(roots.values()):
        parser.error("Supply at least one source, site-packages or assets root")
    raise SystemExit(check(roots, source, assets))
