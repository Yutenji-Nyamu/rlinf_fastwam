"""GAR 185 joint training adapter. Apply after accum.patch to a NEW deck copy.

joint_worker185.patch(folder, provider='labels185:open_reader')
Provider open_reader(cfg, rank) -> read(keys: numpy int64 [B]) -> dict
    start [B] zero-based observation, spans [B,2] inclusive one-based (0,0 for inactive),
    features [B,5,3,16,2048], visible bool [B,5,3,16].
The current fill path and GAR compact inference weights remain unchanged.
"""
import contextlib
from contextvars import ContextVar
from copy import copy
import importlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
_CURRENT = ContextVar("gar185_micro", default=None)
PREFIX = "gar185_space."


def patch(folder, provider="labels185:open_reader"):
    """Patch the isolated worker template once, without touching its 182 parent."""
    folder = Path(folder).resolve()
    if folder.name.startswith("train182-") or (folder/"passed143.json").exists():
        raise ValueError("requires a fresh deck")
    file = folder/"train142_worker.py"
    src = file.read_text()
    if "'gar185-five'" not in src or "not self.partial185" not in src:
        raise ValueError("apply accum.patch first")
    def once(a,b):
        nonlocal src
        if src.count(a)!=1:
            raise ValueError("unexpected train142_worker template "+repr(a))
        src = src.replace(a,b)

    once("from style_cache152 import open_mixed",f"""from style_cache152 import open_mixed
import sys
sys.path.insert(0, {str(HERE)!r})
import joint_worker185 as joint185""")
    once("        model.sft_forward=MethodType(forward,model)",
         f"""        joint185.install(self,model,{provider!r})
        model.sft_forward=MethodType(forward,model)""")
    once("        return super().get_train_model_output((obs,a.view(torch.int32),lengths,keys))",
         """        with joint185.batch(self,keys):
            return super().get_train_model_output((obs,a.view(torch.int32),lengths,keys))""")
    start = src.index("    errors=bridge116._call(")
    stop = src.index("    from guide182 import weighted",start)
    old = src[start:stop]
    once(old,"    with joint185.capture(model) as taps:\n"+''.join("    "+line for line in old.splitlines(True)))
    once("    return weighted(errors,valid,m)",
         "    return joint185.combine(model,taps,weighted(errors,valid,m),y,a,valid)")
    once("        ckpt.save(self,save_path,step)",
         """        with patch.object(ckpt,'write_rank',joint185.writer(ckpt.write_rank)):
            ckpt.save(self,save_path,step)""")
    once("    def save_checkpoint(self,save_path,step=0):",
         """    def load_checkpoint(self,load_path):
        with patch.object(ckpt,'load_rank',joint185.reader(ckpt.load_rank)):
            return super().load_checkpoint(load_path)

    def save_checkpoint(self,save_path,step=0):""")
    compile(src,str(file),"exec")
    file.write_text(src)


def install(worker,model,provider):
    """Called before FSDP and optimizer construction, after the original scope checks."""
    if worker.cfg.actor.get("fill159",False):
        return
    import torch
    from objective185 import Auxiliary
    from inverse185 import ROOT,inverse
    module, factory = provider.split(":")
    opener = getattr(importlib.import_module(module),factory)
    with torch.random.fork_rng(devices=[]),torch.device("cpu"):
        torch.random.default_generator.manual_seed(185)
        aux = Auxiliary(ROOT/"x185/kinematics.npz",inverse(worker.cfg),model.action_out_proj.in_features)
    # Expose all learned parameters to the root FSDP. FK and inverse buffers live
    # outside FSDP so mixed-precision buffer casting cannot round the calibration.
    if any(not n.startswith('space.') for n,_ in aux.named_parameters()):
        raise RuntimeError("unexpected trainable component")
    dev = model.action_out_proj.weight.device
    if dev.type=='meta':
        raise RuntimeError("joint185 expects materialized action projection")
    model.add_module("gar185_space",aux.space.to(device=dev,dtype=model.action_out_proj.weight.dtype))
    worker._aux185 = aux
    worker._labels185 = opener(worker.cfg,worker._rank)
    worker.scope117 += sum(p.numel() for p in aux.space.parameters() if p.requires_grad)


@contextlib.contextmanager
def batch(worker,keys):
    if worker.cfg.actor.get('fill159',False):
        yield
        return
    import torch
    index = torch.as_tensor(keys).detach().cpu().long().numpy()
    labels = worker._labels185(index)
    if set(labels) != {'start','spans','features','visible'}:
        raise ValueError('expected start, spans, features, visible')
    token = _CURRENT.set((worker,labels,int(worker.step117)))
    try:
        yield
    finally:
        _CURRENT.reset(token)


@contextlib.contextmanager
def capture(model):
    """Native and prefix-hit paths directly call Gemma submodules, not layer.forward."""
    if _CURRENT.get() is None:
        if hasattr(model,'gar185_space'):
            raise RuntimeError('joint model invoked without training keys')
        yield None
        return
    expert = model.paligemma_with_expert.gemma_expert.model
    if len(expert.layers)!=18:
        raise ValueError("expected 18 AE blocks")
    taps = []
    def after_block(module,inputs):
        # Next norm's argument is the exact residual after the preceding block.
        taps.append(inputs[0])
    def velocity(module,inputs,output):
        taps.append(output)
    # No slicing or detach inside checkpoints. Remove observers before backward
    # recomputation. x[1]..x[17] feed the next blocks, x[18] feeds the final norm.
    with contextlib.ExitStack() as stack:
        for layer in list(expert.layers)[1:]:
            stack.callback(layer.input_layernorm.register_forward_pre_hook(after_block).remove)
        stack.callback(expert.norm.register_forward_pre_hook(after_block).remove)
        stack.callback(model.action_out_proj.register_forward_hook(velocity).remove)
        yield taps


def combine(model,taps,action,noise,commands,real):
    if taps is None:
        return action
    import torch
    if len(taps)!=19 or taps[-1].shape!=commands.shape or any(not v.requires_grad for v in taps):
        raise RuntimeError(f'expected 18 differentiable AE states and velocity, got {len(taps)} tensors')
    worker,labels,step = _CURRENT.get()
    dev = commands.device
    aux = worker._aux185
    # Only fixed geometry buffers need transferring. Never move a sharded module.
    if aux.scale.device!=dev:
        aux.tcp.to(dev)
        aux.scale = aux.scale.to(dev)
        aux.offset = aux.offset.to(dev)
    if model.gar185_space is not aux.space:
        aux.space = model.gar185_space
    def to(key,dtype=None):
        return torch.as_tensor(labels[key]).to(device=dev,dtype=dtype,non_blocking=True)
    with torch.autocast(dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda'):
        loss,stats=aux(action=action,noise=noise,velocity=taps[-1],commands=commands,real=real,
            layers=taps[:-1],spans=to('spans',torch.long),start=to('start',torch.long),
            features=to('features'),visible=to('visible',torch.bool),step=step)
    # Preserve the original scalar loss contract and both microbatch reductions.
    # Only copy diagnostics on measured updates. No persistent graph references.
    if step<12 or (step+1)%100==0:
        v=torch.stack(list(stats.values())).float()
        if not worker.partial185:
            worker._first185=v
        else:
            values=((worker._first185+v)*.5).tolist()
            worker.stats142["aux185"]=dict(step=step+1,**dict(zip(stats,values)))
    return loss


def writer(original):
    """Retain readout weights with the rank's optimizer, not in inference payload."""
    def write(folder,rank,state,policy,verified=None):
        state=copy(state)
        m=copy(state["model"])
        train={k:m.pop(k) for k in list(m) if k.startswith(PREFIX)}
        if not train:
            raise RuntimeError("missing GAR185 joint weights")
        state["model"]=m
        state["aux185"]=train
        return original(folder,rank,state,policy,verified)
    return write


def reader(original):
    def load(folder,rank,model):
        state=original(folder,rank,model)
        train=state.pop("aux185")
        if not train or any(not k.startswith(PREFIX) for k in train):
            raise RuntimeError("invalid GAR185 resume")
        state["model"].update(train)
        return state
    return load
