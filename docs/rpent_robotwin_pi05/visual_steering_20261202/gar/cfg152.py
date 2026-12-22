"""One-step CFG. Keep visual history, noise, instruction, state and sparse points identical."""
import os
STYLES={5:('normal',1.),6:('fast',1.),7:('careful',1.),8:('lift_high',1.),9:('',0.)}
STYLES.update({10+3*j+k:(s,w) for j,w in enumerate((1.5,2.)) for k,s in enumerate(('fast','careful','lift_high'))})

def combine(y,n,w):
    return y[:n]+w*(y[n:2*n]-y[:n])

def paired(inputs,service,channel):
    import torch
    style,w=STYLES[channel]
    words=inputs['task_descriptions']
    n=len(words)
    assert 0<n<=8 and len(service.active_noise)==n
    tagged=['Style: '+style+'. '+s for s in words]if style else words
    if w in (0.,1.):return dict(inputs,task_descriptions=tagged)
    # Keep both rows inside the legacy numerical width. Each row has independent attention.
    pair={k:(v if v is None else torch.cat((v,v),0))for k,v in inputs.items() if k!='task_descriptions'}
    pair['task_descriptions']=words+tagged
    service.active_noise=torch.cat((service.active_noise,service.active_noise),0)
    return pair

def apply(source):
    def edit(a,b):
        nonlocal source
        assert source.count(a)==1,a
        source=source.replace(a,b)
    edit('        seen=[]','        seen.clear()')
    edit('    raw,known,receipts=unpack(reqs)',"""    from cfg152 import paired,combine,STYLES
    seen=[]
    channel,={r['gar']['channel'] for r in reqs}
    style,w=STYLES[channel]
    raw,known,receipts=unpack(reqs)
    n=len(reqs)
    assert n<=8
    expected=[]
    guided=w>1
    for item in receipts:item.update(style=style,cfg=w,branches=1+int(guided))
    if guided:
        known=np.concatenate((known,known))
""")
    edit("    values,mask=padded(","    if guided:scaled=np.concatenate((scaled,scaled))\n    values,mask=padded(")
    edit("        x=once(model,observation,noise,values['goals'],mask)","""        from width152 import predict as run_network
        x,calls=run_network(service,once,model,observation,noise,values['goals'],mask,
                            n*(1+int(guided)),channel,[r['gar'] for r in reqs],receipts)
        expected[:]=[(k,50,32) for k in calls]
        from cfg152 import trial
        trial(service,once,model,observation,noise,values['goals'],mask,x,seen)
        if guided:
            if not torch.equal(noise[:n],noise[n:2*n]):raise ValueError('CFG noise mismatch')
            diff=combine(x,n,w)
            x=torch.cat((diff,x[n:]),dim=0)""")
    edit("            actions,extra=predict(*args,**kwargs)","""            original,=args
            actions,extra=predict(paired(original,service,channel),**kwargs)
            actions=actions[:n]""")
    edit("if os.environ.get('GAR_BUDGET') in ('5','6'):","if int(os.environ['GAR_BUDGET'])>=5:")
    edit("        if seen!=[(16,50,32)]:","        if seen!=expected:")
    edit("Expected one call, got {seen}","Expected {expected}, got {seen}")
    return source

def trial(service,once,net,obs,z,goals,bits,reference,seen):
    # Run only inside the isolated preflight. Keep the original 16-row result for execution.
    if getattr(service,'measured152',False):return
    service.measured152=True
    from pathlib import Path
    output=Path(service.metrics)
    if not any(p.startswith('smoke-')for p in output.parts):return
    import dataclasses,torch,json,statistics,traceback,time
    at=len(seen)
    stats=[]
    def cut(obj,b):
        if isinstance(obj,dict):return {k:cut(v,b)for k,v in obj.items()}
        if isinstance(obj,torch.Tensor):return obj[:b]
        if dataclasses.is_dataclass(obj):
            return dataclasses.replace(obj,**{k.name:cut(getattr(obj,k.name),b)for k in dataclasses.fields(obj)if k.init})
        return obj
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for b in (16,1,4,16):
                x=cut(obs,b);t=[]
                for i in range(6):
                    torch.cuda.synchronize()
                    ts=time.perf_counter()
                    pred=once(net,x,z[:b],goals[:b],bits[:b])
                    torch.cuda.synchronize()
                    t.append(round((time.perf_counter()-ts)*1000,4))
                diff=(pred[0,:,:14]-reference[0,:,:14]).abs()
                stats.append(dict(width=b,ms=statistics.median(t[1:]),max_abs=float(diff.max()),different=int((diff>0).sum())))
    except Exception:
        stats.append(dict(error=traceback.format_exc()[-400:]))
    finally:
        del seen[at:]
    output.with_suffix('.width152.json').write_text(json.dumps(stats))
