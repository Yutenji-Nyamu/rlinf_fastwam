"""Exercise independent fast-disk slots and persistent archives on small checkpoints."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from size_checkpoint_storage import rotate
from size_fit_curve import loss_selection


with TemporaryDirectory() as place:
    root=Path(place)
    hot=root/"hot"
    hot.mkdir()
    folder=root/"action-expert-raw"
    stored={}
    values={}
    for step,loss in ((500,2),(1000,1),(1500,3),(2000,.5)):
        ckpt=folder/"checkpoints"/f"global_step_{step}"
        weights=Path("actor/model_state_dict/full_weights.pt")
        (ckpt/weights.parent).mkdir(parents=True)
        (ckpt/"size_complete.json").write_text(json.dumps({"step":step,"stage":folder.name}))
        (ckpt/"size_policy.json").write_text(json.dumps({"update_scope":"action_expert"}))
        (ckpt/weights).write_bytes(b"recorded-"+str(step).encode())
        (ckpt/"optimizer").write_bytes(b"optimizer-state")
        values.update((i,loss) for i in range(step-499,step+1))
        stored[step]=ckpt
        stored={s:d for s,d in stored.items() if d.is_dir()}
        assert rotate(folder,hot,stored,values)
        best=1000 if step==1500 else step
        assert (hot/"latest"/weights).read_bytes()==(stored[step]/weights).read_bytes()
        assert (hot/"best-loss"/weights).read_bytes()==(stored[best]/weights).read_bytes()
        assert len(list(hot.glob("global_step_*/"+weights.as_posix())))==len({step,best})
        assert all((d/weights).exists()==(s%1000==0 or s in {step,best}) for s,d in stored.items())
        for mid in range(500,step+1,1000):
            ev=folder/"evaluation-weights"/f"global_step_{mid}"
            assert (ev/weights).read_bytes()==b"recorded-"+str(mid).encode()
            assert not (ev/"optimizer").exists() and not (ev/"size_complete.json").exists()
            if mid in stored and (stored[mid]/weights).exists():
                assert (ev/weights).samefile(stored[mid]/weights)
    assert set(json.loads((folder/"checkpoint-loss-history.json").read_bytes()))=={"500","1000","1500","2000"}
    windows=[dict(last=n,n=100,mean_loss=values[n]) for n in range(100,2001,100)]
    candidates=loss_selection(folder,windows)
    assert [row["step"] for row in candidates]==[500,1000,1500,2000]
    assert Path(candidates[0]["checkpoint"]).parent.name=="evaluation-weights"
    print("4 saves: latest/best rotate on Data; 1000/2000 resume; 500/1500 retain exact inference weights after rotation.")
