"""Exercise independent fast-disk slots and persistent archives on small checkpoints."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from size_checkpoint_storage import rotate


with TemporaryDirectory() as place:
    root=Path(place)
    hot=root/"hot"
    hot.mkdir()
    folder=root/"action-expert-raw"
    stored={}
    values={}
    for step,loss in ((500,2),(1000,1),(1500,3),(2000,.5)):
        ckpt=folder/"checkpoints"/f"global_step_{step}"
        ckpt.mkdir(parents=True)
        (ckpt/"size_complete.json").write_text(json.dumps({"step":step,"stage":folder.name}))
        (ckpt/"size_policy.json").write_text(json.dumps({"update_scope":"action_expert"}))
        (ckpt/"weights").write_bytes(b"recorded-"+str(step).encode())
        values.update((i,loss) for i in range(step-499,step+1))
        stored[step]=ckpt
        stored={s:d for s,d in stored.items() if d.is_dir()}
        assert rotate(folder,hot,stored,values)
        best=1000 if step==1500 else step
        assert (hot/"latest/weights").read_bytes()==(stored[step]/"weights").read_bytes()
        assert (hot/"best-loss/weights").read_bytes()==(stored[best]/"weights").read_bytes()
        assert len(list(hot.glob("global_step_*/weights")))==len({step,best})
        assert all((d/"weights").exists()==(s%1000==0 or s in {step,best}) for s,d in stored.items())
    assert set(json.loads((folder/"checkpoint-loss-history.json").read_bytes()))=={"500","1000","1500","2000"}
    print("4 saves: latest/best share or diverge correctly; 1000/2000 archived, superseded 500/1500 retired")
