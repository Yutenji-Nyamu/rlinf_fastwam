"""Reuse the native expert's scene description before the real same-seed reset."""
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import hashlib


def setup_context(bank, seed, allowed):
    if not allowed or not bank or bank.get("task") not in ("blocks_ranking_size","put_object_cabinet"):
        return nullcontext()
    from robotwin.envs import vector_env as vector
    entry=bank["by_seed"][str(seed)]
    key=bank.get("runtime_sources",{}).get("vector_env")
    if (not key or hashlib.sha256(Path(vector.__file__).read_bytes()).hexdigest()!=key or
            not all(entry["expert"].values())):
        return nullcontext()
    original=vector.SubEnv.setup_task

    def from_receipt(sub):
        if sub.task_name!=bank["task"] or sub.env_seed!=seed:
            return original(sub)
        sub.close()
        sub.task=vector.class_decorator(sub.task_name)
        sub.episode_info_list=[dict(entry["episode_info"])]

    return patch.object(vector.SubEnv,"setup_task",from_receipt)
