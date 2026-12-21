"""CPU-only fixture. Generate, resume and assemble a real 32-example draw."""
from pathlib import Path
import json
import tempfile
import sys
import torch
from omegaconf import OmegaConf
from unittest.mock import patch
import size_pools
from endpoint141_direct import FullWindows
from endpoint141_plan import rows, summary, noise
from endpoint141_bank import spec, render, merge, get_pair, check_pack


def verify(cfg,teacher):
    assert not torch.cuda.is_available()
    torch.set_num_threads(6)
    torch.manual_seed(141)
    cfg.data.num_workers = 0
    cfg.runner.resume_dir = None
    ids, meta = spec(cfg,6000)
    result = dict(plan=summary(ids))
    print("PLAN",json.dumps(result),flush=True)
    # Check order, noise and digest of the next 500 updates after a save.
    pools = json.loads(Path(cfg.data.size_manifest).read_bytes())
    restarted = FullWindows(pools, {}, meta["seed"], 500, 6000, 32)
    for pos in range(16000):
        _, row, frame, _ = restarted.locate(pos)
        assert ids[pos + 16000] == row["offset"] + frame
    for step in [0,499,500,501,5999]:
        r0,r1 = [rows(step,r).tolist() for r in (0,1)]
        joined = torch.stack([noise(r0,meta["seed"]),noise(r1,meta["seed"])],dim=1).flatten(0,1)
        assert torch.equal(joined,noise(range(32*step,32*(step+1)),meta["seed"]))
    cfg.runner.max_steps = 1
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        for rank in (0,1):
            render(OmegaConf.create(OmegaConf.to_container(cfg)),teacher,folder,1,rank,torch.device("cpu"))
            render(OmegaConf.create(OmegaConf.to_container(cfg)),teacher,folder,1,rank,torch.device("cpu"))
        bank = merge(cfg,folder,1)
        correct = 0
        for rank in (0,1):
            with patch.object(size_pools,"PoolWindows",FullWindows):
                loader, _ = size_pools.build_loader(cfg,2,rank)
            batch = next(iter(loader))
            z, target = get_pair(bank,batch,rank,0)
            assert torch.equal(z,noise(rows(0,rank),meta["seed"]))
            assert torch.equal(target[...,:14],bank["target"][rank::2])
            assert not target[...,14:].any()
            correct += len(z)
            try:
                get_pair(bank,batch,1-rank,0)
            except ValueError:
                pass
            else:
                raise AssertionError("Incorrect sharding accepted")
        result.update(verified_rows=correct, wrong_rank_rejected=True,
                      resume_draws=16000, teacher_packs_reused=2)
    print("VERIFY141",json.dumps(result),flush=True)


if __name__=="__main__":
    verify(OmegaConf.load(sys.argv[1]),Path(sys.argv[2]))
