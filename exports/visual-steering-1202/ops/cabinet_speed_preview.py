"""Time multi-slot drawer jobs before the upstream weights exist, with independent scratch manifests."""
from pathlib import Path
import hashlib
import cabinet_stages as cs
from cabinet_speed import qualify
from cabinet_experiment import read, save
from size_eval192_weights import HOT

def main(slot):
    root=cs.ROOT/"preview43"
    root.mkdir(exist_ok=True)
    cs.FAST=root/"scratch-jobs"
    bank=read(HOT/"slot2-privileged-final"/"size_slots.json")["tables"]
    parent=Path(bank["task" if slot==2 else "subtask_small"]["checkpoint"])
    path=parent/"size_prompt.pt"
    assert path.is_file()
    job,cfg=cs.make_cfg(slot,"grasp",parent)
    assert cfg.data.size_phase_clip and (cfg.data.size_guided==(slot==3))
    save(root/f"placeholder-{slot}.json",dict(slot=slot,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source=parent.parent.name,
        shape=1018+512*slot,phase="grasp",recipe=read(job/"recipe.json")))
    print("preview",slot,job,flush=True)
    cs.precompute(slot,cfg)
    qualify(slot,"grasp",job,cfg,root,cs.q.status)

if __name__=="__main__":
    import sys
    main(int(sys.argv[1]))
