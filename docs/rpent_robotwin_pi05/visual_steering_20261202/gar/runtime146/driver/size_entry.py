"""Use the standard Sidney distributed runner and placement with the size-task worker."""
import hydra
import torch.multiprocessing as mp
from rlinf.config import validate_cfg
from rlinf.runners.sft_runner import SFTRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from train142_worker import One143 as SizeWorker


@hydra.main(version_base="1.1", config_path=None, config_name=None)
def main(cfg):
    cfg = validate_cfg(cfg)
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster).get_strategy("actor")
    worker = SizeWorker
    if cfg.actor.get("size_recompute"):
        from size_recompute_probe import SizeRecomputeWorker
        worker = SizeRecomputeWorker
    elif cfg.actor.get("size_checkpoint_trial"):
        from size_checkpoint_trial import SizeCheckpointTrial
        worker = SizeCheckpointTrial
    actor = worker.create_group(cfg).launch(cluster, name=cfg.actor.group_name, placement_strategy=placement)
    runner = SFTRunner(cfg=cfg, actor=actor)
    runner.init_workers()
    if cfg.actor.get("size_recompute"):
        actor.measure_recompute().wait()
    elif cfg.actor.get("size_checkpoint_trial"):
        actor.measure_snapshot().wait()
    else:
        runner.run()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
