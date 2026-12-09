"""Exercise independent readers, concurrent publishers and the frame-scan process boundary on CPU."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import tempfile

import torch

from size_pools import SequentialFrames
from size_shared_vision import SharedFrames


def rows(ids, view):
    return torch.stack([torch.full((2, 3), 10*key + view, dtype=torch.bfloat16) for key in ids])


def publish(folder, ids):
    bank = SharedFrames(folder, {"frames":5,"model":"first"}, (2,3))
    for view in range(3):
        bank.publish(ids,view,rows(ids,view))


def check():
    contexts=mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as folder:
        rank0=contexts.Process(target=publish,args=(folder,[0,1,2]))
        rank1=contexts.Process(target=publish,args=(folder,[2,3]))
        rank0.start();rank1.start()
        for process in (rank0,rank1):
            process.join(40)
            assert process.exitcode==0
        bank=SharedFrames(folder, {"frames":5,"model":"first"}, (2,3))
        assert bank.initial_frames==4 and bank.all_present([3,2,2,0])
        for view in range(3):
            assert torch.equal(bank.fetch([3,2,2,0],view),rows([3,2,2,0],view))
        # A producer dying before publishing a readiness byte leaves the row a miss.
        bank.features[4,0].fill(123)
        assert not bank.all_present([4])
        publish(folder,[4])
        assert bank.complete_frames()==5 and torch.equal(bank.fetch([4],0),rows([4],0))
        other=SharedFrames(folder,{"frames":5,"model":"changed"},(2,3))
        assert other.initial_frames==0 and other.key!=bank.key
        scan=pickle.loads(pickle.dumps(SequentialFrames([{},{}],2,32)))
        assert len(scan)==32 and [int(scan[k]["size_visual_frame"]) for k in [0,1,2,31]]==[0,1,1,1]
    print(json.dumps(dict(passed=True, checks=["spawn","concurrent writes","cross-process reuse",
          "duplicate keys and order","unpublished row","changed identity","padded official scan"])))


if __name__=="__main__":
    check()
