"""One host-local, immutable feature bank for official clean sorting frames."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from size_pools import raw_root

VIEWS = 3
FEATURE_SHAPE = (256, 2048)
HOST_BANK = Path("/dev/shm") / f"size-siglip-{os.getuid()}"


def source_identity(cfg, pool="raw"):
    """Key the immutable training bundle, its image files and the installed transform code."""
    import inspect
    import openpi.models_pytorch.preprocessing_pytorch as preprocess
    import openpi.transforms as transforms
    import transformers
    from omegaconf import OmegaConf
    manifest = json.loads(Path(cfg.data.size_manifest).read_bytes())
    regrasp = set(manifest) == {"raw","critical","recovery"}
    if pool not in manifest or not (regrasp or set(manifest) in ({"raw"}, {"raw","marked"}, {"marked"})):
        raise ValueError("Unsupported sorting pools")
    rows = manifest[pool]
    task = cfg.data.get("size_task", "blocks_ranking_size")
    expected_frames = {"blocks_ranking_size": 23170, "put_object_cabinet": 13460}[task]
    root = raw_root(task).resolve() if pool == "raw" else Path(rows[0]["root"]).resolve()
    info = json.loads((root/"meta/info.json").read_bytes())
    count = int(info["total_frames"])
    episodes = 50
    if regrasp and pool == "recovery":
        episodes = int(info["total_episodes"])
        expected_frames = sum(json.loads(x)["length"] for x in (root/"meta/episodes.jsonl").read_text().splitlines())
        if task != "put_object_cabinet" or not episodes or count <= 0:
            raise ValueError("Missing drawer recovery episodes")
    if len(rows) != episodes or any(Path(row["root"]).resolve() != root for row in rows):
        raise ValueError("Expected one immutable image source per pool")
    if len({row["scene"] for row in rows}) != episodes:
        raise ValueError("Expected distinct trajectories")
    if count != expected_frames or cfg.actor.model.openpi.sft_image_augmentation:
        raise ValueError(f"Expected immutable unaugmented {task} frames, n={expected_frames}")
    digest = hashlib.sha256()
    for path in sorted(q for q in root.rglob("*") if q.is_file()):
        stat = path.stat()
        digest.update(f"{path.relative_to(root)} {stat.st_size} {stat.st_mtime_ns}\n".encode())
    for module in (preprocess, transforms):
        digest.update(Path(inspect.getfile(module)).read_bytes())
    config = OmegaConf.to_container(cfg.actor.model.openpi_data, resolve=True)
    return dict(version=1, frames=count, cameras=["base","left_wrist","right_wrist"],
                root=str(root), data_transform=digest.hexdigest(), input_config=config,
                model_config=cfg.actor.model.openpi.config_name, torch=str(torch.__version__),
                transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                micro_batch=int(cfg.actor.micro_batch_size), shape=FEATURE_SHAPE, dtype="bfloat16")


def visual_identity(tower):
    digest = hashlib.sha256()
    matched = set()
    for name, value in tower.paligemma.named_parameters():
        section = next((k for k in ("vision_tower","multi_modal_projector") if k in name), None)
        if section:
            matched.add(section)
            chunk = value.detach().reshape(-1).cpu().contiguous()
            digest.update(str((name, tuple(value.shape), value.dtype)).encode())
            digest.update(memoryview(chunk.view(torch.uint8).numpy()))
    if len(matched) != 2:
        raise ValueError("Both the frozen vision encoder and projector must identify this bank")
    return digest.hexdigest()


class SharedFrames:
    def __init__(self, directory, identity, shape=FEATURE_SHAPE):
        serialized = json.dumps(identity, sort_keys=True)
        self.key = hashlib.sha256(serialized.encode()).hexdigest()
        self.folder = Path(directory) / self.key
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = (self.folder/"writer.lock").open("a+b")
        frames = int(identity["frames"])
        dims = (frames, VIEWS, *shape)
        self.total = frames
        self.written = 0
        self.reused = False
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        try:
            meta = self.folder/"identity.json"
            self.reused = meta.exists()
            if self.reused and meta.read_text() != serialized:
                raise ValueError("Unexpected shared visual bank identity")
            for name, size in (("features.bf16", math.prod(dims)*2), ("ready.u8", frames*VIEWS)):
                p = self.folder/name
                if self.reused:
                    if p.stat().st_size != size:
                        raise ValueError(f"Incomplete shared bank file {name}")
                else:
                    with p.open("wb") as stream:
                        os.posix_fallocate(stream.fileno(), 0, size)
            if not self.reused:
                tmp = meta.with_suffix(".next")
                tmp.write_text(serialized)
                tmp.replace(meta)
            self.ready = np.memmap(self.folder/"ready.u8", dtype=np.uint8, mode="r+", shape=(frames,VIEWS))
            self.features = np.memmap(self.folder/"features.bf16", dtype=np.uint16, mode="r+", shape=dims)
            if Path(directory) == HOST_BANK and not self.ready.any():
                from size_vision_snapshot import restore_empty
                restore_empty(self)
            self.initial_frames = self.complete_frames()
        finally:
            fcntl.flock(self.lock, fcntl.LOCK_UN)

    def complete_frames(self):
        return int(np.all(self.ready, axis=1).sum())

    def all_present(self, frames):
        if min(frames)<0 or max(frames)>=self.total:
            raise IndexError("Frame is outside the shared raw sorting pool")
        return bool(self.ready[list(frames)].all())

    def fetch(self, frames, view):
        return torch.from_numpy(self.features[list(frames),view]).view(torch.bfloat16)

    def publish(self, frames, view, features):
        if features.dtype != torch.bfloat16 or tuple(features.shape[1:]) != self.features.shape[2:]:
            raise ValueError(f"Unexpected vision dtype or shape {features.dtype} {features.shape}")
        missing = {k:i for i,k in enumerate(frames) if not self.ready[k,view]}
        if not missing:
            return
        rows = features[list(missing.values())].detach().contiguous().cpu().view(torch.uint16).numpy()
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        try:
            for k, row in zip(missing, rows):
                if not self.ready[k,view]:
                    self.features[k,view] = row
                    self.ready[k,view] = 1
                    self.written += 1
        finally:
            fcntl.flock(self.lock, fcntl.LOCK_UN)


def open_for_training(cfg, tower):
    manifest = json.loads(Path(cfg.data.size_manifest).read_bytes())
    if set(manifest)=={"marked"}:
        # Isolate marked image precomputation. Training always requires the raw source.
        if (cfg.actor.get("size_recompute") or {}).get("kind")!="shared-vision-build":
            raise ValueError("A single marked source is reserved for the image builder")
        identity=source_identity(cfg,"marked")
        identity["vision_sha256"]=visual_identity(tower)
        return SharedFrames(HOST_BANK,identity)
    identity = source_identity(cfg)
    identity["vision_sha256"] = visual_identity(tower)
    expected = cfg.actor.get("size_shared_vision_key")
    if expected and expected != hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest():
        return None
    raw = SharedFrames(HOST_BANK, identity)
    if set(manifest) == {"raw","critical","recovery"}:
        if any(x["root"] != manifest["raw"][0]["root"] for x in manifest["critical"]):
            raise ValueError("Critical windows must index the same clean episodes")
        other = source_identity(cfg, "recovery")
        other["vision_sha256"] = identity["vision_sha256"]
        if other["root"] == identity["root"]:
            raise ValueError("Recovery frames must use a separate cache")
        return PairedFrames(dict(raw=manifest["raw"], marked=manifest["recovery"]),
                            raw, SharedFrames(HOST_BANK, other))
    if "marked" not in manifest:
        return raw
    other = source_identity(cfg, "marked")
    other["vision_sha256"] = identity["vision_sha256"]
    if other["root"] == identity["root"]:
        raise ValueError("Marked images must have their own cache identity")
    return PairedFrames(manifest, raw, SharedFrames(HOST_BANK, other))


class PairedFrames:
    """Unpack the source ID assigned by PoolWindows. Each rank gets one pool per batch."""
    def __init__(self, pools, raw, marked):
        sources = {pools["raw"][0]["root"]: raw, pools["marked"][0]["root"]: marked}
        self.banks = [sources[key] for key in sorted(sources)]
        self.key = raw.key + "+" + marked.key
        self.total = raw.total + marked.total
        self.initial_frames = raw.initial_frames + marked.initial_frames

    @property
    def written(self):
        return sum(bank.written for bank in self.banks)

    def complete_frames(self):
        return sum(bank.complete_frames() for bank in self.banks)

    def _resolve(self, keys):
        source, = {index >> 40 for index in keys}
        return self.banks[source], [index & ((1 << 40) - 1) for index in keys]

    def all_present(self, frames):
        bank, indices = self._resolve(frames)
        return bank.all_present(indices)

    def fetch(self, frames, view):
        bank, indices = self._resolve(frames)
        return bank.fetch(indices, view)

    def publish(self, frames, view, features):
        bank, indices = self._resolve(frames)
        bank.publish(indices, view, features)
