"""Small local-only synthetic saves. On the server run with CUDA_VISIBLE_DEVICES=''."""
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import gar_storage118 as g

RAW = (50000, 46000, 30000)
GUIDED = (50000, 45000, 30000)
GiB = 1 << 30
WEIGHT_BYTES = 16573944856
FULL_BYTES = WEIGHT_BYTES + 17954789749 + 20740857269


def save(job, step):
    root = g.path(job, step)
    for file in (g.WEIGHTS, *g.SHARDS):
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).write_bytes(f"{step} {file}".encode("ascii"))
    g.write_json(root / g.POLICY, dict(step=step, kind="full", gar_guided=job.name == g.GUIDED))
    g.write_json(root / g.FULL, dict(step=step, stage=job.name))


def footprint(job):
    full = list(job.glob("checkpoints/global_step_*/size_complete.json"))
    infer = list(job.glob("checkpoints/global_step_*/inference-only.json"))
    assert len(full) + len(infer) == len(list((job / "checkpoints").glob("global_step_*")))
    return len(full) * FULL_BYTES + len(infer) * WEIGHT_BYTES


def exercise(tmp, blocked, overlap=True):
    raw = tmp / g.RAW
    save(raw, 9000)
    (g.path(raw, 9000) / g.WEIGHTS).unlink()
    (g.path(raw, 9000) / g.POLICY).unlink()
    save(raw, 9500)  # Historical 117 save with no per-step loss cache.
    summary = {}
    for job, keep, start, parent in ((raw, RAW, 10000, None),
                                    (tmp / g.GUIDED, GUIDED, 500, str(g.path(raw, 46000)))):
        peak = 0
        cold = tmp / "cold" / job.name
        for step in range(start, 50001, 500):
            save(job, step)
            peak = max(peak, footprint(job))
            # Make both fixed guided candidates the best. Must keep the third!
            loss = {50000: 0.01, 45000: 0.02, 34500: 0.03}.get(step, 1.0 / step * 1e5)
            if not parent or not overlap:
                loss = {15500: 0.01, 27500: 0.02}.get(step, 1.0 / step * 1e5)
            r = g.commit(job, step, loss, keep, parent)
            assert r["full"] == [step] and len(r["best"]) == 1
            if step == 10000 and not parent:
                assert not g.path(raw, 9000).exists() and not g.path(raw, 9500).exists() and g.check(raw, 10000)
            if step == 11000:
                assert not g.check(job, 10000) and 10000 in r["pending"]
            if not blocked and (step == 11000 or (step >= 20000 and step % g.EVERY == 0)):
                g.archive(job, cold)
                g.archive(job, cold)  # idempotent
            if step == 11500 and not blocked:
                assert not g.path(job, 10000).exists()
            if step == 35000 and parent and overlap:
                assert r["evaluation"] == [50000, 34500, 45000]
        expected = [50000, 34500 if overlap else 15500, 45000] if parent else list(RAW)
        assert g.candidates(job) == expected
        assert r["best"] == ([50000] if parent and overlap else [15500])
        assert not g.path(job, 27500).exists() and not g.path(job, 49500).exists()
        if blocked:
            assert r["pending"] == [10000, 30000, 50000]
            assert r["skipped"] == [20000, 40000]
            assert all((g.path(job, s) / g.WEIGHTS).is_file() for s in r["pending"])
            g.archive(job, cold)
        dest = cold / "evaluation-weights"
        archives = list(dest.glob("global_step_*"))
        assert len(archives) == (3 if blocked else 5)
        for directory in archives:
            s = int(directory.name[12:])
            assert (directory / g.WEIGHTS).read_text() == f"{s} {g.WEIGHTS}"
            assert not (directory / g.FULL).exists()
            assert not (directory / g.SHARDS[0]).exists()
            assert g.read(job / "archive118" / f"{s}.json")["sha256"][g.WEIGHTS] == g.digest(directory / g.WEIGHTS)
        if not parent:
            g.seal(job, g.path(job, 46000))
            g.seal(job, g.path(job, 46000))
            assert g.check(job, 50000) and not g.path(job, 49500).exists()
            assert g.candidates(job) == list(RAW)
        for s in r["best"]:
            assert (g.path(job, s) / g.WEIGHTS).is_file()
        summary[job.name] = dict(peak=round(peak / GiB, 2), final=round(footprint(job) / GiB, 2),
                                 archives=len(archives), evaluation=expected)
    # The guided peak is bounded even if all optional archives are blocked.
    assert peak < 170 * GiB and footprint(raw) + peak < 280 * GiB
    summary["combined_upper_GiB"] = round((footprint(raw) + peak) / GiB, 2)
    return summary


def two_rank(rank, job, rendezvous):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank)
    try:
        xs = [float(1 + rank)] * 500
        g.rotate(job, 500, xs, RAW, None)
        assert not xs
    finally:
        dist.destroy_process_group()


def main():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    with tempfile.TemporaryDirectory(prefix="gar-save118-") as directory:
        tmp = Path(directory).resolve()
        with patch.object(g, "kick"):
            print(json.dumps(dict(overlap=exercise(tmp / "overlap", False), normal=exercise(tmp / "ok", False, False),
                                  outage=exercise(tmp / "outage", True, False))))
        job = tmp / "safety" / g.RAW
        save(job, 500)
        g.write_json(g.path(job, 500) / g.FULL, dict(step=500, stage="foreign"))
        try:
            g.commit(job, 500, 1.0, RAW, None)
        except ValueError:
            assert (g.path(job, 500) / g.SHARDS[1]).is_file()
        else:
            raise AssertionError("foreign marker accepted")
        import torch.multiprocessing as mp
        job = tmp / "two-rank" / g.RAW
        save(job, 500)
        mp.start_processes(two_rank, args=(job, (tmp / "gloo").as_uri()), nprocs=2, start_method="fork")
        assert g.read(job / "checkpoint-loss-history.json") == {"500": 1.5}
        print("two-rank CPU mean=1.5, foreign checkpoint protected")


if __name__ == "__main__":
    main()
