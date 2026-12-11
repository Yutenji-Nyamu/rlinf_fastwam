"""Batch contiguous frame rows across three cameras for one pinned host transfer."""
import json
import statistics
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf


class PinnedFrames:
    def __init__(self,bank):
        self.bank=bank
        self.host=None
        self.done=None
        self.count=0

    def take(self,keys):
        if min(keys)<0 or max(keys)>=self.bank.total:
            raise IndexError("Frame outside visual bank")
        shape=(len(keys),*self.bank.features.shape[1:])
        if self.done is not None:
            self.done.synchronize()
        if self.host is None or self.host.shape!=shape:
            self.host=torch.empty(shape,dtype=torch.bfloat16,pin_memory=True)
        # clip avoids NumPy's buffering for mode=raise. All indices are checked above.
        np.take(self.bank.features,keys,axis=0,mode='clip',out=self.host.view(torch.uint16).numpy())
        device=self.host.cuda(non_blocking=True)
        self.done=torch.cuda.current_stream().record_event()
        self.count+=1
        return device.transpose(0,1).contiguous()


@contextmanager
def stage_features(bank, stage):
    packed = None
    def fetch(keys, view):
        nonlocal packed
        if view == 0:
            packed = stage.take(keys)
        value = packed[view]
        if view == 2:
            packed = None
        return value
    with patch.object(bank,"fetch",new=fetch):
        yield


def run_host_test(worker,p,measure):
    from size_slot2_attention_trial import attention_mode
    root=Path(p.output).parent
    cfg=OmegaConf.create(OmegaConf.to_container(p,resolve=True))
    cfg.profile=False

    def run(name,mode):
        path=root/name
        path.mkdir(exist_ok=True)
        cfg.output=str(path)
        with mode as calls:
            measure(worker,cfg)
        if isinstance(calls,list):
            assert len(calls)>0
            (path/f"attention-calls-{worker._rank}.json").write_text(json.dumps(len(calls)))
        dist.barrier()

    def read(name):
        return [json.loads((root/name/f"rank-{i}.json").read_text()) for i in (0,1)]
    def times(name):
        return list(map(max,zip(*(r["seconds"] for r in read(name)))))
    def exact(name):
        rows, base = read(name), read("native")
        if not all(all(x[k]==y[k] for k in ("raw","initial","controlled_inputs","checked_losses"))
                   for x,y in zip(rows,base)):
            return False
        rank=worker._rank
        def shard(n):
            return torch.load(root/n/f"numerics-rank-{rank}.pt",weights_only=True,map_location="cpu")
        a,b = shard(name),shard("native")
        equal = all(torch.equal(x,b[k][i]) for k in ("gradient","delta") for i,x in a[k].items())
        flag=torch.tensor(int(equal),device=torch.cuda.current_device())
        dist.all_reduce(flag,op=dist.ReduceOp.MIN)
        return bool(flag.item())

    baseline_names=list(dict.fromkeys(("native","native-repeat",Path(p.output).name)))
    baselines=[times(n) for n in baseline_names]
    def faster(name):
        t=times(name)
        return all(statistics.median(t[i:i+4])<statistics.median(b[i:i+4])
                   for b in baselines for i in (0,4))

    # Confirm the promising score kernel before independent host and QK tests.
    run("confirm-fuse-score",attention_mode("fuse-score"))
    if exact("confirm-fuse-score") and exact("fuse-score") and faster("fuse-score") and faster("confirm-fuse-score") and worker._rank==0:
        (root/"confirmed-extra.json").write_text(json.dumps({"name":"fuse-score","seconds":times("confirm-fuse-score")}))
    stage=PinnedFrames(worker.frame_features.shared)
    run("host-pack-v2",stage_features(worker.frame_features.shared,stage))
    assert stage.count==2+cfg.warmup+cfg.steps
    (root/"host-pack-v2"/f"host-{worker._rank}.json").write_text(json.dumps({
        "batches":stage.count,"pinned_bytes":stage.host.numel()*stage.host.element_size()}))
    from functools import partial
    from size_activation_policy import retain_joint_layers
    from size_host_activation import STATS
    before=STATS.copy()
    with patch("size_worker.retain_joint_layers",partial(retain_joint_layers,host_mlp_layers=(4,10))):
        path=root/"two-projections-host"
        path.mkdir(exist_ok=True)
        cfg.output=str(path)
        measure(worker,cfg)
    transfers={k:v-before[k] for k,v in STATS.items()}
    assert min(transfers.values())>0
    (path/f"transfers-{worker._rank}.json").write_text(json.dumps(transfers))
    run("skip-products",attention_mode("skip-products"))
    for name in ("host-pack-v2","skip-products"):
        if faster(name) and exact(name):
            mode=(stage_features(worker.frame_features.shared,stage) if name=="host-pack-v2" else attention_mode(name))
            run("confirm-"+name,mode)
