"""Time forward linear layers, including activation replay, separately from the throughput sample."""
from contextlib import ExitStack
from unittest.mock import patch

import torch


def linear_times(worker, update):
    intervals = []
    starts = {}
    context = ["backward_replay"]

    def kind(name):
        path=name.replace("._fsdp_wrapped_module","")
        unit=path.rsplit(".",1)[-1]
        tower="language" if ".paligemma." in path else "action" if ".gemma_expert." in path else "other"
        if ".mlp." in path and unit in {"gate_proj","up_proj","down_proj"}:
            return tower+"_mlp"
        if ".self_attn." in path and unit in {"q_proj","k_proj","v_proj","o_proj"}:
            return tower+"_attention_projection"
        return None

    def event():
        e=torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def begin(module, args):
        starts[module] = (context[0], event())

    def finish(label):
        def end(module,args,output):
            phase,start=starts.pop(module)
            intervals.append((phase,label,start,event()))
        return end

    native=worker.get_train_model_output
    def forward(batch):
        context[0]="forward"
        try:
            return native(batch)
        finally:
            context[0]="backward_replay"

    with ExitStack() as stack:
        for name,module in worker.model.named_modules():
            label=kind(name)
            if label and isinstance(module,torch.nn.Linear):
                stack.enter_context(module.register_forward_pre_hook(begin))
                stack.enter_context(module.register_forward_hook(finish(label)))
        stack.enter_context(patch.object(worker,"get_train_model_output",new=forward))
        update()
    torch.cuda.synchronize()
    groups={}
    for phase,label,start,stop in intervals:
        row=groups.setdefault(phase+"_"+label,dict(ms=0.,calls=0))
        row["ms"]+=start.elapsed_time(stop)
        row["calls"]+=1
    return groups
