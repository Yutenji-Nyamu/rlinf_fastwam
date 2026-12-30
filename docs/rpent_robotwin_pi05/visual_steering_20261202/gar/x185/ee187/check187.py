"""GPU-free reduction check and explicitly scoped, opt-in same-input kernel test."""
import json, time, hashlib, os, sys, importlib.util
from pathlib import Path
import numpy as np
from build187ap import HERE,CPP,EXPECTED,sha,fix
DIR=HERE.parent
if os.environ.get("EE187_FAMILY")=="jit":HERE=DIR/"jit"

def load_pair(variant,install=False):
    """Load verified binaries, only in the current worker. No other files changed."""
    import torch
    assert str(torch.__version__)=='2.7.1+cu126'
    assert variant in ('stock','fixed')
    mods={}
    for n,rawsha in EXPECTED.items():
        assert sha(CPP/(n+'_kernel.cu'))==rawsha
        leaf=n+'_cu'
        meta=json.loads((HERE/(variant+'.json')).read_bytes())
        info=meta['modules'][n]
        binary=(HERE/info['path']).resolve()
        assert binary.parent==HERE/variant/n and sha(binary)==info['sha256']
        target='curobo.curobolib.'+leaf if install else 'private_'+variant+'.'+leaf
        assert target not in sys.modules
        spec=importlib.util.spec_from_file_location(target,binary)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if install:
            import curobo.curobolib as base
            sys.modules[target]=module
            setattr(base,leaf,module)
        mods[n]=module
    if install:
        from curobo.curobolib import opt,ls
        assert opt.lbfgs_step_cu is mods['lbfgs_step'] and ls.line_search_cu is mods['line_search']
    return mods

def cpu():
    # Validate the active-lane algorithm on every possible positive CUDA block size.
    # Integer example magnitudes also fit exactly in a float32 sum.
    rng=np.random.default_rng(187)
    a=rng.integers(-9,10,size=(1024,1024))
    inrange=np.arange(1024)<np.arange(1,1025)[:,None]
    a[~inrange]=0
    def tree(x):
        v=x.copy()
        for i in (1,2,4,8,16):v[...,:-i]=v[...,:-i]+v[...,i:]
        return v[...,0]
    blocks=tree(a.reshape(1024,32,32))
    assert np.all(tree(blocks)==a.sum(1))
    # Simulate an old partial second warp receiving ones in unwritten scratch.
    examples={}
    for n in (6,96,128,160,168,192,196,224,256):
        q=(n+31)//32;needed=1<<(q-1).bit_length()
        stale=np.r_[np.full(q-1,32),n-(q-1)*32,np.ones(needed-q)]
        examples[n]=dict(warps=q,dirty_example=int(sum(stale)),clean=n)
    for k in EXPECTED:
        raw=(CPP/(k+'_kernel.cu')).read_text()
        assert raw==(HERE/'stock'/(k+'_kernel.cu')).read_text()
        assert fix(k,raw)==(HERE/'fixed'/(k+'_kernel.cu')).read_text()
    result=dict(tested_widths=len(a),synthetic=examples,installed_version='0.7.8')
    print(result)
    (DIR/'cpu.json').write_text(json.dumps(result,indent=2)+'\n')

def cases(dim,m,b,key):
    # Positive definite diagonal quadratic with a nontrivial secant history.
    rng=np.random.default_rng(key)
    s=rng.normal(size=(m,dim)).astype('f')
    diag=np.linspace(.5,2.,dim,dtype='f')
    y=s*diag;rho=(1/(s*y).sum(-1)).astype('f')
    q=rng.normal(size=dim).astype('f')
    g=rng.normal(size=dim).astype('f')
    x0=(q-rng.normal(size=dim)).astype('f')
    g0=g-(q-x0)*diag
    snew,ynew=(q-x0).astype('d'),(g-g0).astype('d')
    ss=np.vstack([s[1:],snew]);yy=np.vstack([y[1:],ynew])
    rr=np.r_[rho[1:].astype('d'),1/(snew@ynew)]
    v=g.astype('d');alpha=np.empty(m)
    for i in reversed(range(m)):
        alpha[i]=rr[i]*(ss[i]@v);v-=alpha[i]*yy[i]
    v*=(snew@ynew)/(ynew@ynew)
    for i in range(m):v+=ss[i]*(alpha[i]-rr[i]*(yy[i]@v))
    params=[np.zeros((b,dim),dtype='f')]
    for a in (rho[:,None,None],y[:,:,None],s[:,:,None]):params.append(a[:,None].repeat(b,1))
    for a in (q,g,x0,g0):params.append(a[None].repeat(b,0))
    assert np.isfinite(v).all() and all(p.dtype==np.float32 for p in params)
    return params,-v

def guard():
    card=int(os.environ['CUDA_VISIBLE_DEVICES'])
    permit=json.loads((DIR/'permit.json').read_bytes())
    assert permit['owner']==os.getppid()==int(os.environ['EE187_OWNER']) and 0<=time.time()-permit['begin']<20
    assert not (DIR/'done.json').exists() and card==5 and json.loads(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']).read_bytes())['physical_gpu']==card
    return card

def probe():
    card=guard()
    import torch
    assert torch.cuda.device_count()==1
    n=512
    result=[]
    first=time.monotonic()
    mods={k:load_pair(k) for k in ['stock','fixed']}
    for width,m in [(6,6),(128,15),(168,15),(168,27)]:
        params,ref=cases(width,m,n,143)
        def gpu(p):return [torch.from_numpy(a).cuda() for a in p]
        initial=gpu(params)
        distract=gpu(cases(width,m,n,167)[0])
        for k in mods:
            fn=mods[k]['lbfgs_step'].forward
            def call(src):
                return fn(*(a.clone() for a in src),.1,n,m,width,True,True)[0].reshape(n,width)
            seq=[]
            for _ in range(8):
                call(distract)
                seq.append(call(initial))
            y=torch.stack(seq).cpu().numpy().reshape(-1,width)
            unique=len({a.tobytes()for a in y})
            valid=np.isfinite(y).all(-1)
            errors=np.linalg.norm(y[valid]-ref,axis=-1)/np.linalg.norm(ref)
            result.append(dict(variant=k,width=width,history=m,identical_inputs=len(y),unique=unique,
                nonfinite=int((~valid).sum()),max_relerr=float(max(errors)) if len(errors) else None))
            print(result[-1],flush=True)
    msg=dict(card=card,seconds=time.monotonic()-first,probes=result)
    with (DIR/sys.argv[2]).open('x')as f:json.dump(msg,f,allow_nan=False,indent=2)

if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='cpu':
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        for n,m in [(6,6),(128,15),(168,15),(168,27)]:cases(n,m,2,143)
        cpu()
    elif cmd=='load':
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        modules=load_pair(sys.argv[2],True)
        import torch
        assert not torch.cuda.is_initialized()
        print('CPU imported',sys.argv[2],{k:Path(v.__file__).name for k,v in modules.items()})
    elif cmd=='probe':
        assert sys.argv[2]==Path(sys.argv[2]).name and sys.argv[2].endswith('.json')
        probe()
