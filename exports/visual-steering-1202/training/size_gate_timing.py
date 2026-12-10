"""CUDA event windows for a real Gemma MLP's activation and gate product."""
from contextlib import ExitStack
from unittest.mock import patch
import torch


def measure_gate(worker, run):
    spans, starts = [], {}
    phase = ["backward_replay"]
    def mark():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event
    def start(tag, layer):
        def hook(*args):
            starts[tag,layer] = (phase[0],mark())
        return hook
    def stop(tag, layer):
        def hook(*args):
            item=starts.pop((tag,layer),None)
            if item:spans.append((item[0]+"_"+tag,item[1],mark()))
        return hook
    native=worker.get_train_model_output
    def forward(batch):
        phase[0]="forward"
        try:return native(batch)
        finally:phase[0]="backward_replay"
    with ExitStack() as stack:
        tower=worker.model.module.paligemma_with_expert
        embed=tower.embed_image
        def cached_view(*args,**kwargs):
            begin=mark()
            value=embed(*args,**kwargs)
            spans.append(("fetch_cached_view",begin,mark()))
            return value
        stack.enter_context(patch.object(tower,"embed_image",new=cached_view))
        for name,module in worker.model.named_modules():
            if ".paligemma." not in name or not name.endswith(".mlp") or not hasattr(module,"gate_proj"):continue
            # Installed GemmaMLP computes act(gate_proj(x)) * up_proj(x), then down_proj.
            stack.enter_context(module.act_fn.register_forward_pre_hook(start("gelu",name)))
            stack.enter_context(module.act_fn.register_forward_hook(stop("gelu",name)))
            stack.enter_context(module.up_proj.register_forward_hook(start("multiply",name)))
            stack.enter_context(module.down_proj.register_forward_pre_hook(stop("multiply",name)))
        stack.enter_context(patch.object(worker,"get_train_model_output",new=forward))
        run()
    torch.cuda.synchronize()
    result={}
    for tag,begin,end in spans:
        row=result.setdefault(tag,dict(calls=0,ms=0.))
        row["calls"]+=1
        row["ms"]+=begin.elapsed_time(end)
    return result
