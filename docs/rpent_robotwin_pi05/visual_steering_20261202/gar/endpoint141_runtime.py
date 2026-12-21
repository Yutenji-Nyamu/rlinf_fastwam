"""Ensure both the RLinf actor and the driver's child processes can import Direct."""
from pathlib import Path
import os


def actor_environment(cfg):
    label = cfg.cluster.component_placement.actor.node_group
    group, = [x for x in cfg.cluster.node_groups if x.label == label]
    environment, = group.env_configs
    if str(environment.node_ranks) != "0":
        raise ValueError("Use the original one-node drawer run")
    return environment


def add_endpoint_path(cfg):
    # RLinf's override mode takes the node-group PYTHONPATH over the driver's.
    env = actor_environment(cfg)
    setting, = [row for row in env.env_vars if "PYTHONPATH" in row]
    folder = str(Path(__file__).resolve().parent)
    setting.PYTHONPATH = os.pathsep.join(dict.fromkeys([folder, *setting.PYTHONPATH.split(os.pathsep)]))
    return setting.PYTHONPATH
