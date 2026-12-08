"""Exercise the real prompt tables and mixed-request grouping with a CPU embedding fixture."""
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from size_prompts import load_slot_bank
from size_policy_service import SizePolicy, batched_pi05
from size_runtime import OUT


class Embeddings(nn.Module):
    pi05 = True

    def __init__(self):
        super().__init__()
        self.ref = nn.Parameter(torch.zeros(1))

    def embed_prefix(self, images, masks, text, valid):
        return torch.zeros((len(text),3,2048)), torch.ones((len(text),3),dtype=torch.bool), torch.zeros((len(text),3))

    def embed_suffix(self, state, actions, time):
        return torch.zeros((len(state),2,1024)), torch.ones((len(state),2),dtype=torch.bool), torch.ones((len(state),2)), None


def main():
    rows = {"task":8, "subtask_small":16, "mark_small":32, "subtask_middle":32, "recovery_regrasp":8}
    dirs = {k:OUT/"training"/f"prompt-task-{v}"/"checkpoints"/"global_step_10000" for k,v in rows.items()}
    base = json.loads((dirs["task"]/"size_policy.json").read_bytes())["base_model"]
    spec = dict(base_model=base,tables={k:dict(checkpoint=str(d),table="task") for k,d in dirs.items()})
    policy=object.__new__(SizePolicy)
    policy.bank_keys=frozenset(rows)
    policy.model=Embeddings()
    load_slot_bank(policy.model,Path("."),spec)
    routes=[["mark_small","subtask_small","task"],["subtask_middle","task"],
            ["recovery_regrasp","mark_small","subtask_small","task"],["mark_small","subtask_small","task"],["task"]]
    inputs=[{batched_pi05.REQUEST_KEY:dict(id=i,prompt_route=route)} for i,route in enumerate(routes)]
    groups=[]

    def sample(self, batch):
        groups.append([r[batched_pi05.REQUEST_KEY]["id"] for r in batch])
        txt=torch.zeros((len(batch),1))
        v,vm,_=self.model.embed_prefix(None,None,txt,None)
        a,am,_,_=self.model.embed_suffix(txt,None,None)
        results=[]
        for j,r in enumerate(batch):
            req=r[batched_pi05.REQUEST_KEY]
            pairs=[self.model.size_prompts[k] for k in req["prompt_route"]]
            expected_v=torch.cat([p.vision for p in pairs])
            expected_a=torch.cat([p.action for p in pairs])
            assert torch.equal(v[j,2:-1],expected_v) and torch.equal(a[j,:-2],expected_a)
            assert vm[j].all() and am[j].all()
            results.append(req["id"])
        return results

    with patch.object(batched_pi05.BatchedPi05,"_predict_group",sample):
        assert policy._predict_group(inputs)==list(range(len(inputs)))
    # The route context must return to the resident task on the next call.
    plain=policy.model.embed_prefix(None,None,torch.zeros((1,1)),None)[0]
    assert plain.shape[1]==3+rows["task"]
    report=dict(requests=len(inputs),subbatches=groups,preserved_order=True,both_embeddings_exact=True,
                genuine_sorting_tables=[8,16,32],real_subtask_weights_trained=False)
    (OUT/"size-slot-service-check.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
