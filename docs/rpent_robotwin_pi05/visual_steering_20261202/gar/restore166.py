"""GAR 159 complete pool. Python 3.10+, standard library. Keep the two original releases."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request
import zipfile

BASE = "https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/"

def digest(f):
    h = hashlib.sha256()
    with f.open("rb") as s:
        for b in iter(lambda: s.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()

def read(f):
    return json.loads(f.read_bytes())

def fetch(key, path, expected=None):
    if path.is_file() and (not expected or digest(path) == expected):
        return
    if path.exists():
        raise ValueError(f"Incorrect local file, keep it separate before retrying: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    if tmp.is_symlink():
        raise ValueError(tmp)
    with urllib.request.urlopen(BASE + key, timeout=180) as r, tmp.open("wb") as w:
        shutil.copyfileobj(r, w, 4 << 20)
    if expected and digest(tmp) != expected:
        raise ValueError(f"Download mismatch: {key}")
    os.replace(tmp, path)

def child(root, name):
    if not name or "\\" in name or ".." in name.split("/") or name.startswith("/"):
        raise ValueError(name)
    p = root / name
    if p.resolve() != p.absolute() or not p.resolve().is_relative_to(root.resolve()):
        raise ValueError(p)
    return p

def restore(pool, files, out):
    out.mkdir(parents=True, exist_ok=False)
    base, dense = out / "base149", out / "dense158"
    base.mkdir()
    dense.mkdir()
    for key, src in files.items():
        if not key.endswith(".zip"):
            continue
        with zipfile.ZipFile(src) as z:
            for name in z.namelist():
                if key.startswith("149/"):
                    f = child(base, name)
                else:
                    if not name.startswith("episodes/"):
                        raise ValueError(name)
                    f = child(dense, name[len("episodes/"):])
                f.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as s, f.open("xb") as dst:
                    shutil.copyfileobj(s, dst, 1 << 20)
    for line in (base / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        if digest(child(base, name)) != sha:
            raise ValueError(name)
    m = read(base / "mix143.json")
    for row in m["all"]:
        folder = child(base, row["pool"])
        if not folder.is_dir():
            raise ValueError(folder)
        row["root"] = str(folder.resolve())
    (base / "mix149-local.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf8")
    shutil.copyfile(files["166/manifest159.json"], dense / "manifest159.json")
    rows = read(dense / "manifest159.json")
    for row in rows:
        folder = child(dense, row["key"])
        hashes = read(folder / "pass.json")["sha"]
        for name in ("q.npy", "rgb.npy", "execution.npz"):
            if digest(folder / name) != hashes[name]:
                raise ValueError(folder / name)
    n = sum(b-a for row in m["all"] for a,b in row["spans"])
    anchors = len(read(base / "bank148.json")["rows"])
    count = len(m["all"]) + len(rows)
    starts = n + anchors + sum(len(r["starts"]) for r in rows)
    if (count, starts, anchors) != (498, 116079, 12):
        raise ValueError((count, starts, anchors))
    (out / "pool.json").write_text(json.dumps(pool, indent=2), encoding="utf8")
    print(f"Restored {count} episodes, {starts} training starts to {out}")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("downloads", type=Path)
    ap.add_argument("output", type=Path, nargs="?")
    ap.add_argument("--local", action="store_true", help="Use only existing files.")
    args = ap.parse_args()
    root = args.downloads.resolve()
    index = root / "166/pool.json"
    if not args.local:
        fetch("166/pool.json", index)
    pool = read(index)
    files = {}
    for key, row in pool["files"].items():
        if key.split("/")[0] not in ("149", "159", "166") or len(key.split("/")) != 2:
            raise ValueError(key)
        dst = child(root, key)
        if not args.local:
            fetch(key, dst, row["sha256"])
        elif digest(dst) != row["sha256"]:
            raise ValueError(key)
        if dst.stat().st_size != row["bytes"]:
            raise ValueError(key)
        files[key] = dst
        print(len(files), key, flush=True)
    if sum(k.endswith(".zip") for k in files) != 59:
        raise ValueError("Incomplete index")
    if args.output:
        restore(pool, files, args.output.resolve())
    else:
        print("All volumes verified. Pass a new output directory to unpack.")

if __name__ == "__main__":
    main()
