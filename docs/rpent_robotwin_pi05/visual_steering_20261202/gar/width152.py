"""Reduce only the padded evaluation batch. Validate the actual client, prediction and padding route."""
from pathlib import Path
import dataclasses
import torch

def cut(v,n=4):
    if isinstance(v,dict):return {k:cut(item,n) for k,item in v.items()}
    if isinstance(v,torch.Tensor):return v[:n]
    if dataclasses.is_dataclass(v):
        return dataclasses.replace(v,**{f.name:cut(getattr(v,f.name),n) for f in dataclasses.fields(v) if f.init})
    return v

def predict(service,once,net,obs,z,goals,bits,active,channel,labels,audit):
    # The outer serving interface stays B16. Only the first 'active' rows can enter an action.
    full=lambda:once(net,obs,z,goals,bits)
    route='style-selection152' in Path(service.metrics).parts
    eligible=route and active<=4
    if not hasattr(service,'width152'):service.width152={}
    bank=service.width152
    key=(channel,active,any(item.get('goals') for item in labels))
    seen=bank.get(key,0)
    paired=eligible and seen>=0 and (seen<24 or seen%64==0)
    for entry in audit:entry.update(network_rows=16,shadow4=False)
    if seen<0 or not eligible:return full(),[16]
    ref=full() if paired else None
    # A rejected candidate always returns the full prediction. All valid rows, not only row 0.
    y=once(net,cut(obs),z[:4],goals[:4],bits[:4])
    if paired:
        match=torch.equal(y[:active],ref[:active])
        for entry in audit:entry.update(shadow4=True,width_match=match)
        bank[key]=seen+1 if match else -1
        return ref,[16,4]
    bank[key]=seen+1
    for entry in audit:entry.update(network_rows=4)
    return torch.cat((y,y[-1:].expand(12,*y.shape[1:])),dim=0),[4]
