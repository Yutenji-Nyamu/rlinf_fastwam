"""Isolated no-device build. The only numerical changes are three block sums and their scratch space."""
import hashlib, json, os, re, sys, time, subprocess
from importlib.util import find_spec
from importlib.metadata import version
from pathlib import Path

HERE=Path(__file__).resolve().parent/'ap'
HERE.mkdir(exist_ok=True)
CPP=Path(find_spec('curobo').origin).parent/'curobolib'/'cpp'
EXPECTED={
    'lbfgs_step':'0decd2ad0cafa31d15cd43454bddfc3f9e7c43ea1ee3b298c067743af83e4656',
    'line_search':'17491544dfa93fe3b499d63b3d20a64dcf0be5ae76f297f415ab9d9fb69db870',
}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def replace(text,old,new,count):
    out,n=re.subn(old,lambda match:new,text,flags=re.MULTILINE)
    if n!=count:raise ValueError((old,n,count))
    return out

def fix(name,text):
    # Read from a named active lane in every shuffle. A missing neighbor receives
    # its own lane (valid), but contributes exactly zero to the addition.
    helper="""
template<class T>
__device__ __forceinline__ T gar_sum_neighbor(unsigned active, T x, int distance) {
    unsigned me = threadIdx.x & 31u;
    unsigned src = me + distance;
    bool exists = src < 32u && ((active >> src) & 1u);
    T candidate = __shfl_sync(active, x, exists ? src : me);
    return exists ? candidate : T(0);
}
"""
    text=replace(text,r'^namespace Curobo\s*$','namespace Curobo',1)
    text=text.replace('namespace Curobo',helper+'\nnamespace Curobo',1)
    n=2 if name=='lbfgs_step' else 1
    text=replace(text,r'__shfl_down_sync\(mask, val, ', 'gar_sum_neighbor(mask, val, ',6 if n==2 else 5)
    text=replace(text,r'^\s*unsigned mask2 = __ballot_sync\(FULL_MASK, threadIdx.x < elems\);','',n)
    if n==1:
        text=replace(text,r'if \(threadIdx.x < elems\)', 'if (threadIdx.x < 32)',1)
    text=replace(text,r'psum_t val2\s*= data\[threadIdx.x % 32\];',
                 'psum_t val2 = (threadIdx.x >= elems) ? psum_t(0) : data[threadIdx.x];',n)
    text=replace(text,r'__shfl_down_sync\(mask2, val2, shift\)',
                 '__shfl_down_sync(FULL_MASK, val2, shift)',n)
    if n==2:
        text=replace(text,r'history_m \+ 32\) \* sizeof\(float\);',
                     'history_m + 33) * sizeof(float);',1)
    return text

def source(dest,variant):
    assert version('nvidia-curobo')=='0.7.8'
    dest.mkdir(parents=True,exist_ok=True)
    for name,want in EXPECTED.items():
        src=CPP/(name+'_kernel.cu');assert sha(src)==want
        text=src.read_text()
        if variant=='fixed':text=fix(name,text)
        file=dest/src.name
        if not file.exists()or file.read_text()!=text:file.write_text(text)

def build(variant):
    assert variant in ('fixed','stock')
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    os.environ.update(TORCH_CUDA_ARCH_LIST='9.0',CUDA_HOME='/usr/local/cuda',MAX_JOBS='3',
                      PATH=str(Path(sys.executable).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'])
    dest=HERE/variant
    source(dest,variant)
    import torch
    from torch.utils.cpp_extension import load
    assert not torch.cuda.is_available()
    assert str(torch.__version__)=='2.7.1+cu126'
    args=['--threads=2','-O3','--ftz=true','--fmad=true','--prec-div=false','--prec-sqrt=false']
    meta=dict(variant=variant,version=version('nvidia-curobo'),arch='9.0',torch=str(torch.__version__),
              cuda_build=torch.version.cuda,flags=args,inputs={},modules={},compiler=subprocess.check_output(
                  ['/usr/local/cuda/bin/nvcc','-V'],text=True).strip().splitlines()[-1])
    for name in EXPECTED:
        sub=dest/name;sub.mkdir(exist_ok=True)
        src=[CPP/(name+'_cuda.cpp'),dest/(name+'_kernel.cu')]
        if name=='line_search':src.append(CPP/'update_best_kernel.cu')
        for p in [*src,CPP/'helper_math.h']:meta['inputs'][p.name]=sha(p)
        before=time.monotonic()
        mod=load(name+'_cu',sources=list(map(str,src)),build_directory=str(sub),
                 extra_include_paths=[str(CPP)],extra_cflags=['-O3','-g0'],extra_cuda_cflags=args,
                 verbose=True,with_cuda=True)
        so=Path(mod.__file__).resolve()
        assert so.parent==sub and not torch.cuda.is_initialized()
        meta['modules'][name]=dict(sha256=sha(so),path=str(so.relative_to(HERE)),
             seconds=round(time.monotonic()-before,3))
        print('loaded',meta['modules'][name],flush=True)
    for name,want in EXPECTED.items():assert sha(CPP/(name+'_kernel.cu'))==want
    (HERE/(variant+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    print('complete',variant)

if __name__=='__main__':
    if len(sys.argv)==1:
        jobs=[subprocess.Popen([sys.executable,'-Bu',__file__,variant],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),cwd=HERE) for variant in ('fixed','stock')]
        assert all(k.wait()==0 for k in jobs)
    else:build(sys.argv[1])
