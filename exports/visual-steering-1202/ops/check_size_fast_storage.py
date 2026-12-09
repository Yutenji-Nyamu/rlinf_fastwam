"""Exercise rollover, legacy lookup, incomplete saves and prompt milestones on Linux."""
import json
from pathlib import Path
import tempfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"training"))
import size_fast_storage as storage


def checkpoint(j,step):
    p=j/"checkpoints"/f"global_step_{step}"
    p.mkdir(parents=True)
    (p/"payload").write_bytes(str(step).encode())
    (p/"size_complete.json").write_text(json.dumps(dict(step=step,stage=j.name)))
    return p


def main():
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        storage.FAST=root/"data"/"working"
        out=root/"data2"/"experiment"
        names=("action-expert-raw","prompt-task-32")
        storage.write_json(out/"checks"/storage.POLICY,dict(jobs=list(names),reserve_gib=48,archive_floor_gib=0))
        for name in names:
            j=out/"training"/name
            (j/"launches").mkdir(parents=True)
            (j.parent/"tensorboard").mkdir(exist_ok=True)
            checkpoint(j,1500)
            old=j/"checkpoints/global_step_500"
            old.mkdir()
            (old/"inference-only.json").touch()
            assert storage.enable_job(j) and j.is_symlink() and old.is_dir()
            cfg=storage.read(j/storage.POLICY)
            checkpoint(j,2000)
            checkpoint(j,2500)
            (j/"checkpoints/global_step_3000").mkdir()
            scores={"1500":1.5,"2000":1.,"2500":1.2}
            assert storage.roll(j,cfg,scores)["best"]==2000
            assert (j/"latest").resolve().name=="global_step_2500" and (j/"best-loss").resolve().name=="global_step_2000"
            (j/"checkpoints/global_step_3000").rmdir()
            checkpoint(j,3000)
            scores["3000"]=.9
            if name.startswith("prompt"):
                archive = Path(cfg["archive"])
                checkpoint(j,4000)
                scores["4000"]=1.1
                result=storage.roll(j,dict(cfg,archive_floor_gib=10**9),scores)
                assert result["latest"]==4000 and result["best"]==3000
                assert result["archive_deferred_steps"]==[3000,4000]
                assert all((j/"checkpoints"/f"global_step_{s}"/"payload").is_file() for s in (3000,4000))
                assert not (archive/"global_step_4000").exists()
                result=storage.roll(j,cfg,scores)
                assert result["archive_deferred_steps"]==[]
                assert all((archive/f"global_step_{s}"/"payload").is_file() for s in (3000,4000))
            result=storage.roll(j,cfg,scores)
            assert result["best"]==3000 and result["latest"]==(4000 if name.startswith("prompt") else 3000)
            assert (j/"checkpoints"/f'global_step_{result["latest"]}').resolve()==(j/"latest").resolve()
            assert not (j/"checkpoints/global_step_2500").exists()
            earlier=j/"checkpoints/global_step_2000"
            if name.startswith("prompt"):
                assert earlier.is_symlink() and (earlier/"payload").read_bytes()==b"2000"
            else:
                assert not earlier.exists() and not Path(cfg["archive"]).exists()
            assert (j/"checkpoints/global_step_1500/payload").read_bytes()==b"1500"
            assert storage.enable_job(j) and storage.roll(j,cfg,scores)["latest"]==result["latest"]
    print("passed: fast cutover, interrupted save, latest and best, low-space deferral and archive retry")


if __name__=="__main__":
    main()
