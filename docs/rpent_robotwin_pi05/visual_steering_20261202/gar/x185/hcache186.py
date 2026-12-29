"""Private cuRobo 0.7.x worker. Cache construction constants only, including
un-scrambled Halton points. Fresh generator, index state and writable buffers.
No solver/history, completed plan or draws are shared by this layer.
"""
from collections import Counter
from copy import deepcopy
from inspect import signature
stats=Counter()

def enable():
    from curobo.util.sample_lib import HaltonGenerator as HG
    import torch
    if getattr(HG.__init__,'from186',False):return
    init=HG.__init__
    reset=HG.reset
    sig=signature(init)
    cache={}
    fields=('range_b','low_bounds','proj_mat','i_mat','_sample_buffer')
    def token(c):
        if c['store_buffer']!=2000 or type(c['seed'])!=int:return None
        if any(type(c[k]) not in (tuple,list) or len(c[k])!=1 or
               type(c[k][0]) not in (int,float) for k in ('low_bounds','up_bounds')):return None
        p=c['tensor_args']
        return c['ndims'],str(p.device),p.dtype,c['seed'],c['store_buffer'],repr(c['low_bounds']),repr(c['up_bounds'])
    def draw(obj):
        obj._int_gen=torch.Generator(device=obj.tensor_args.device)
        obj._int_gen.manual_seed(obj._seed)
    def new(obj,*a,**kw):
        p=sig.bind(obj,*a,**kw)
        p.apply_defaults()
        c=p.arguments
        key=token(c)
        if key is None:return init(obj,*a,**kw)
        if key not in cache:
            init(obj,*a,**kw)
            cache[key]=(deepcopy(obj.sequencer),{k:getattr(obj,k).clone() for k in fields})
            stats['built']+=1
        else:
            seq,buf=cache[key]
            obj._seed=c['seed']
            obj.tensor_args=c['tensor_args']
            obj.ndims=c['ndims']
            obj._store_buffer=c['store_buffer']
            obj.sequencer=deepcopy(seq)
            for k,v in buf.items():setattr(obj,k,v.clone())
            draw(obj)
            obj._index_buffer=None
            stats['init']+=1
        obj._halton_key186=key
    def rewind(obj):
        key=getattr(obj,'_halton_key186',None)
        if key not in cache or obj._store_buffer!=key[4]:return reset(obj)
        seq,buf=cache[key]
        obj.sequencer=deepcopy(seq)
        obj._sample_buffer=buf['_sample_buffer'].clone()
        draw(obj)
        stats['reset']+=1
    new.from186=True
    HG.__init__=new
    HG.reset=rewind
