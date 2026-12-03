"""Original SFT launch flow with the benchmark-only worker subclass."""
import hydra
import torch.multiprocessing as mp

from rlinf.config import validate_cfg
from rlinf.runners.sft_runner import SFTRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.sft.visual_sft_benchmark_worker import VisualSftBenchmarkWorker


@hydra.main(version_base="1.1", config_path="config", config_name="sidney_visual_benchmark")
def main(cfg):
    cfg = validate_cfg(cfg)
    assert cfg.runner.max_steps == 4 and cfg.runner.save_interval == -1
    assert cfg.runner.val_check_interval == -1 and cfg.runner.resume_dir is None
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster).get_strategy("actor")
    actor = VisualSftBenchmarkWorker.create_group(cfg).launch(
        cluster, name=cfg.actor.group_name, placement_strategy=placement,
    )
    runner = SFTRunner(cfg=cfg, actor=actor)
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
