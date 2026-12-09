"""Small CPU filesystem fixture; no torch, model, Ray or GPU is imported."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import size_tiered_checkpoint as storage


def native(folder, step):
    files = {storage.WEIGHTS: dict(weights=[step, 0.125]),
             "actor/local_shard_checkpoint/checkpoint_rank_0.pt": dict(step=step, optimizer=[1, 2]),
             "actor/local_shard_checkpoint/checkpoint_rank_1.pt": dict(step=step, optimizer=[3, 4])}
    for name, value in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(value))
    storage.write_json(folder / "size_policy.json", dict(kind="full", update_scope="action_expert", step=step))


def main():
    with TemporaryDirectory(prefix="size-tiered-fixture-") as temp:
        root = Path(temp)
        cold, hot = root / "cold" / "action-expert-raw", root / "hot" / "action-expert-raw"
        legacy = cold / "checkpoints" / "global_step_1000"
        native(legacy, 1000)
        storage.write_json(legacy / "size_complete.json", dict(step=1000, stage=cold.name))
        config = storage.configure(hot, cold, reserve_bytes=0)
        values = {i: 2.0 for i in range(1, 1001)}

        def save(step, loss, break_pointer=False):
            logical = cold / "checkpoints" / f"global_step_{step}"
            (logical / "actor").mkdir(parents=True)
            stage = storage.prepare_save(config, logical, step)
            native(stage, step)
            if break_pointer:
                with patch.object(storage, "replace_link", side_effect=OSError("simulated power gap")):
                    try:
                        storage.commit_save(config, stage, step, time.monotonic())
                    except OSError as error:
                        if str(error) != "simulated power gap":
                            raise
                assert (hot / logical.name / "size_complete.json").is_file()
                storage.repair(config)
            else:
                storage.commit_save(config, stage, step, time.monotonic())
            values.update({i: loss for i in range(step - 499, step + 1)})
            # Loading through the existing resume path reads the unchanged native layout.
            assert pickle.loads((logical / "actor/local_shard_checkpoint/checkpoint_rank_1.pt").read_bytes())["step"] == step
            return logical

        first = save(1500, 1.0, break_pointer=True)
        copy = storage.shutil.copyfile
        calls = []
        def interrupted(source, dest):
            calls.append(str(source))
            if len(calls) == 2:
                raise OSError("simulated interrupted archive file")
            return copy(source, dest)
        with patch.object(storage.shutil, "copyfile", side_effect=interrupted):
            try:
                storage.reconcile(config, values)
            except OSError:
                pass
        assert first.is_symlink() and (first / "size_complete.json").is_file()
        assert not (cold / "evaluation-weights/global_step_1500/inference-only.json").exists()
        with patch.object(storage.shutil, "copyfile", wraps=copy) as resumed:
            storage.reconcile(config, values)
            assert resumed.call_count == 1  # Committed weights are not recopied.
        save(2000, 3.0)
        storage.reconcile(config, values)
        save(2500, 4.0)
        result = storage.reconcile(config, values)
        assert (result["latest"], result["best"]) == (2500, 1500)
        archived_full = cold / "checkpoints/global_step_2000"
        assert archived_full.is_symlink() and (archived_full / "size_complete.json").exists()
        assert not (hot / "global_step_2000").exists()
        save(3000, 0.5)
        result = storage.reconcile(config, values)
        assert result["latest"] == result["best"] == 3000
        assert len(list(hot.glob("global_step_*/size_complete.json"))) == 1
        inference = cold / "checkpoints/global_step_1500"
        assert (inference / storage.WEIGHTS).is_file() and not (inference / "size_complete.json").exists()
        assert pickle.loads((inference / storage.WEIGHTS).read_bytes())["weights"][0] == 1500
        assert (legacy / "size_complete.json").is_file() and not legacy.is_symlink()
        def preserve(cold_folder, source, step):
            dest = cold_folder / "evaluation-weights" / source.name
            for rel in (storage.WEIGHTS, "size_policy.json"):
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                os.link(source / rel, dest / rel)
            storage.write_json(dest / "inference-only.json", dict(step=step))
        for step, loss in ((3500, 0.8), (4000, 1.0)):
            logical = cold / "checkpoints" / f"global_step_{step}"
            native(logical, step)  # Subsequent trial saves use the original cold saver.
            storage.write_json(logical / "size_complete.json", dict(step=step, stage=cold.name))
            values.update({i: loss for i in range(step - 499, step + 1)})
            result = storage.reconcile(config, values)
            storage.retire_legacy_cold(config, result, preserve)
            assert result["latest"] == step and result["best"] == 3000
            assert (hot / "latest").resolve().parent == hot
            assert (hot / "best-loss").resolve().parent == hot
            assert not (hot / f"global_step_{step}").is_symlink()
        assert not (cold / "checkpoints/global_step_3500").exists()
        assert (cold / "evaluation-weights/global_step_3500/inference-only.json").is_file()
        assert (cold / "checkpoints/global_step_4000/size_complete.json").is_file()
        assert len(list(hot.glob("global_step_*/size_complete.json"))) == 2
        with patch.object(storage.shutil, "disk_usage") as usage:
            usage.return_value.free = 1
            try:
                storage.prepare_save(config, cold / "checkpoints/global_step_4500", 4500)
                raise AssertionError("Expected capacity rejection")
            except OSError:
                pass
        assert (hot / "latest/size_complete.json").is_file()
        child = "from pathlib import Path; import sys; import size_tiered_checkpoint as s\ntry:\n with s.lock(Path(sys.argv[1]), blocking=False): pass\nexcept OSError: sys.exit(0)\nsys.exit(1)"
        with storage.lock(hot / "rotation.lock"):
            proc = subprocess.run([sys.executable, "-c", child, str(hot / "rotation.lock")],
                                  cwd=Path(__file__).parent, timeout=10)
            assert proc.returncode == 0
        decision, report = hot / "fixture-decision.json", hot / "fixture-receipt.json"
        settings = dict(decision=str(decision), report=str(report), trial_step_multiple=1000)
        storage.write_json(decision, dict(enabled=True, mode="trial"))
        assert storage.mode_for_save(settings, 4500) is None and storage.mode_for_save(settings, 5000) == "trial"
        storage.write_json(report, dict(saved=True))
        assert storage.mode_for_save(settings, 6000) is None
        storage.write_json(decision, dict(enabled=True, mode="enabled"))
        assert storage.mode_for_save(settings, 6500) == "enabled"
        storage.write_json(decision, dict(enabled=False, mode="enabled"))
        assert storage.mode_for_save(settings, 7000) is None
        print(json.dumps(dict(passed=True, scope="CPU filesystem fixture; native GPU reload is separate",
                              checks=["legacy resume", "publish-gap repair", "archive retry without recopy",
                                      "latest+best", "retained bytes only", "trial native-cold retention",
                                      "capacity", "single archiver", "live trial promotion"])))


if __name__ == "__main__":
    main()
