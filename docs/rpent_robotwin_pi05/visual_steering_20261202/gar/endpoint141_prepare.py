"""Build a disposable first-batch bank on CPU in advance of the GPU handoff."""
from pathlib import Path
import sys
import time
import torch
from omegaconf import OmegaConf
import targets140


def prepare(cfg, teacher, dest):
    if torch.cuda.is_available() or dest.exists():
        raise RuntimeError("Need a CPU-only process and a fresh trial path")
    torch.set_num_threads(6)
    torch.manual_seed(141)
    started = time.monotonic()
    _, _, bank = targets140.generate(cfg, teacher, dest, torch.device("cpu"), 2, True, fixture_frames=32)
    assert bank["smoke"] and len(bank["digests"]) == 32
    print("ready", round(time.monotonic()-started, 2), targets140.sha(dest), flush=True)


if __name__ == "__main__":
    prepare(OmegaConf.load(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
