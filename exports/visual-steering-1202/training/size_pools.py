"""Sample episode, phase and frame using deterministic global positions in a B32 update."""
import json
from pathlib import Path

import numpy as np

TASK = "blocks_ranking_size"
DATA = Path("/data2/chenyiteng/visual-steering-20261203/robotwin50")
OUTPUT = Path("/data2/chenyiteng/results/size-ranking-1207")


def read(path):
    return json.loads(path.read_bytes())


def raw_root(task=TASK):
    sources = read(DATA / "source_manifest.json")["sources"]
    return Path(next(x["canonical_root"] for x in sources if x["name"] == task))


def episodes(root):
    return [json.loads(line) for line in (root / "meta/episodes.jsonl").read_bytes().splitlines()]


def raw_manifest(task=TASK):
    root = raw_root(task)
    result = []
    offset = 0
    for row in episodes(root):
        n = row["length"]
        result.append(dict(root=str(root), scene=f"official-{row['episode_index']}",
                           offset=offset, spans=[[0, n]]))
        offset += n
    if len(result) != 50:
        raise ValueError(f"Expected 50 official episodes for {task}")
    return {"raw": result}


def spans(root, ep, length, prefix=0, corrective=False):
    segments = read(root / "annotations" / f"episode_{ep:06d}.json")["segments"]
    result = []
    for segment in segments:
        phase = " ".join(str(segment.get(k, "")).lower() for k in ("semantic_phase","subtask_id"))
        if corrective and any(word in phase for word in ("idle", "wait", "complete", "completion")):
            continue
        start, end = max(prefix, segment["start_frame"]), min(length, segment["end_frame"] + 1)
        if end > start:
            result.append((start, end))
    return result


def review_files(directories):
    for folder in dict.fromkeys([DATA / "collected-random-review-1206", *directories]):
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        yield from sorted(folder.glob(f"*-{TASK}-*/finished.json"))


def teacher_start(review, length):
    lineage, = read(review / "source_manifest.json")["lineage"]
    segments = lineage["recorded_phase_spans"]
    teacher, = [s for s in segments if s["phase"] == "teacher"]
    if lineage["successful"] is not True or teacher["end_frame"] != length - 1:
        raise ValueError(f"Expected a native-success corrective suffix in {review}")
    return teacher["start_frame"]


def build_manifest(marked, extra_reviews=(), feedback=()):
    raw = raw_root()
    pools = {"raw": [], "marked": [], "recovery": []}
    official = episodes(raw)
    if len(official) != 50 or [r["episode_index"] for r in episodes(marked)] != list(range(50)):
        raise ValueError("Expected the 50 official size-ranking episodes")
    for root, key in [(raw, "raw"), (marked, "marked")]:
        offset = 0
        for row in episodes(root):
            ep, n = row["episode_index"], row["length"]
            assert n == official[ep]["length"]
            intervals = [[0, n]] if key == "raw" else spans(root, ep, n)
            pools[key].append(dict(root=str(root), scene=f"official-{ep}", offset=offset, spans=intervals))
            offset += n

    seen = set()
    for path in review_files(extra_reviews):
        record = read(path)
        if record["review"] != "reviewed":
            continue
        seed, status = record["seed"], record["status"]
        if status not in ("natural_success", "recovered"):
            continue
        if seed in seen:
            raise ValueError(f"Duplicate policy seed {seed} in round manifests")
        seen.add(seed)
        root = path.parent / record.get("joint_directory", "joint")
        if record.get("labels_only"):
            root = marked.parent / "marked-collected" / path.parent.name
        if not (root / "meta/info.json").is_file():
            raise ValueError(f"Materialize the reviewed labels before guidance training: {root}")
        n = episodes(root)[0]["length"]
        if status == "recovered":
            intervals = spans(root, 0, n, prefix=teacher_start(path.parent, n), corrective=True)
            key = "recovery"
        else:
            intervals, key = spans(root, 0, n), "marked"
        if intervals:
            pools[key].append(dict(root=str(root), scene=f"policy-{seed}", offset=0, spans=intervals))
    if not all(pools.values()):
        raise ValueError("Expected at least one reviewed scene in each pool")
    dev = marked.parent / "dev-recovery/pool.json"
    if dev.is_file():
        extra = read(dev)
        if extra["schema"] != "size-dev-recovery-v1":
            raise ValueError(f"Unknown recovery pool format in {dev}")
        scenes = {r["scene"] for pool in pools.values() for r in pool}
        for row in extra["recovery"]:
            root = Path(row["root"])
            episode, = episodes(root)
            n = episode["length"]
            if row["scene"] in scenes or row["offset"] != 0 or not row["spans"]:
                raise ValueError(f"Invalid or duplicate corrective scene {row['scene']}")
            end = 0
            for a, b in row["spans"]:
                if not end <= a < b <= n:
                    raise ValueError(f"Overlapping/out-of-range spans in {row['scene']}")
                end = b
            pools["recovery"].append(row)
            scenes.add(row["scene"])
    seen_by_pool={k:{row["scene"] for row in rows} for k,rows in pools.items()}
    for folder in feedback:
        if not (folder/"round-complete.json").is_file():
            raise ValueError(f"Feedback round is still changing: {folder}")
        extra=read(folder/"pool.json")
        if extra["schema"]!="size-eval-feedback-v1":
            raise ValueError(f"Unknown feedback manifest in {folder}")
        for key in pools:
            for row in extra[key]:
                if row["scene"] in seen_by_pool[key]:
                    continue
                episode,=episodes(Path(row["root"]))
                if not row["spans"] or not all(0<=a<b<=episode["length"] for a,b in row["spans"]):
                    raise ValueError(f"Invalid {key} action windows for {row['scene']}")
                pools[key].append(row)
                seen_by_pool[key].add(row["scene"])
    return pools


class PoolWindows:
    def __init__(self, pools, datasets, seed, start_step, stop_step, global_batch=32, vision_keys=False):
        self.pools, self.datasets, self.seed = pools, datasets, seed
        self.draw = tuple(pools)
        if set(pools) == {"raw", "critical", "recovery"}:
            # A rank reads one visual source per batch. The joint six-position
            # cycle gives 16:32:48 windows over three B32 updates, including on resume.
            self.draw = ("raw","recovery","critical","recovery","critical","recovery")
        self.vision_root_ids = {root: i for i, root in enumerate(sorted(datasets))} if vision_keys else None
        self.start = start_step * global_batch
        self.count = (stop_step - start_step) * global_batch

    def __len__(self):
        return self.count

    def locate(self, ix):
        pos = self.start + ix
        keys = self.draw
        key = keys[pos % len(keys)]
        rng = np.random.default_rng([self.seed, pos])
        rows = self.pools[key]
        row = rows[rng.integers(len(rows))]
        # One reviewed recovery has a single-frame grasp boundary followed by
        # a 681-frame correction. Equal phase weights would repeat that one
        # boundary on half the episode's draws. Balance scenes, then time.
        lengths = [end - begin for begin, end in row["spans"]]
        position = int(rng.integers(sum(lengths)))
        for (start, stop), length in zip(row["spans"], lengths):
            if position < length:
                break
            position -= length
        frame = start + position
        return key, row, frame, min(stop - frame, 50)

    def __getitem__(self, ix):
        _, row, frame, valid = self.locate(ix)
        index = row["offset"] + frame
        item = dict(self.datasets[row["root"]][index], size_action_count=np.int32(valid))
        if self.vision_root_ids is not None:
            item["size_visual_frame"] = np.int64((self.vision_root_ids[row["root"]] << 40) + index)
        return item


class SequentialFrames:
    """Visit each real transformed frame once; the last B32 is padded with its last frame."""
    def __init__(self, dataset, frames, batch_size):
        self.dataset = dataset
        self.frames = frames
        self.batch_size = batch_size

    def __len__(self):
        return ((self.frames + self.batch_size - 1) // self.batch_size) * self.batch_size

    def __getitem__(self, ix):
        frame = min(ix, self.frames - 1)
        return dict(self.dataset[frame], size_action_count=np.int32(1), size_visual_frame=np.int64(frame))


def build_loader(cfg, world, rank, *, sequential_frames=0):
    import torch
    from openpi.models.model import Observation
    from openpi.training import data_loader as dl
    from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    pools = read(Path(cfg.data.size_manifest))
    datasets = {}
    for root in sorted({x["root"] for pool in pools.values() for x in pool}):
        c = get_openpi_config(cfg.actor.model.openpi.config_name, model_path=cfg.actor.model.model_path,
                              repo_id=resolve_lerobot_repo_id(root), data_kwargs=cfg.actor.model.openpi_data)
        dc = c.data.create(c.assets_dirs, c.model)
        ds = dl.create_torch_dataset(dc, c.model.action_horizon, c.model)
        datasets[root] = dl.transform_dataset(ds, dc)
    start = int(Path(cfg.runner.resume_dir).name.removeprefix("global_step_")) if cfg.runner.resume_dir else 0
    vision_keys = bool(cfg.actor.get("size_vision_cache_gib") or cfg.actor.get("size_vision_trial_keys"))
    dataset = PoolWindows(pools, datasets, cfg.actor.seed, start, cfg.runner.max_steps, cfg.actor.global_batch_size, vision_keys)
    if sequential_frames:
        # Warm the same transformed dataset at the native per-rank batch size.
        # Pad the final batch with its last real frame. Training samplers are independent.
        original, = datasets.values()
        dataset = SequentialFrames(original, sequential_frames, int(cfg.actor.global_batch_size))
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=False)
    loader = dl.TorchDataLoader(dataset, local_batch_size=cfg.actor.micro_batch_size,
                                sampler=sampler, num_workers=cfg.data.num_workers, framework="pytorch")

    class Batches:
        def __iter__(self):
            for batch in loader:
                valid = batch.pop("size_action_count")
                keys = (batch.pop("size_visual_frame"),) if vision_keys else ()
                pair = (Observation.from_dict(batch), batch["actions"])
                if cfg.data.get("size_guided") or cfg.data.get("size_phase_clip"):
                    pair = (*pair, valid)
                yield (*pair, *keys)
    return Batches(), dc
