"""Mirror the live AP JIT flags. Reuse only the read-only wrapper and update_best objects."""
from build187ap import *
import shutil,shlex,concurrent.futures
JIT=HERE.parent/'jit'

def compile_kernel(name):
    module=name+'_cu'
    orig=Path(os.environ['TORCH_EXTENSIONS_DIR'])/module
    spec=(orig/'build.ninja').read_text()
    ninja=Path(sys.executable).with_name('ninja')
    commands=[shlex.split(z) for z in subprocess.check_output([str(ninja),'-t','commands'],cwd=orig,text=True).splitlines()]
    cu=CPP/(name+'_kernel.cu')
    assert sha(cu)==EXPECTED[name]
    src=JIT/'fixed'/name
    src.mkdir(parents=True,exist_ok=True)
    shutil.copy2(CPP/'helper_math.h',src/'helper_math.h')
    (src/cu.name).write_text(fix(name,cu.read_text()))
    obj=name+'_kernel.cuda.o'
    cmd=next(z for z in commands if '-c' in z and str(cu)in z)
    assert Path(cmd[0]).resolve()==Path('/usr/local/cuda-12.9/bin/nvcc').resolve()
    assert cmd[-2:]==['-o',obj] and not Path(obj).is_absolute()
    cmd[cmd.index(str(cu))]=cu.name
    cmd=[a.replace(str(orig)+'/', '') for a in cmd]
    assert all(not a.startswith('/')for a in cmd if a.endswith(('.o','.d')))
    link=commands[-1]
    assert link[0]=='c++' and link[-2:]==['-o',module+'.so']
    assert all(Path(i).name==i for i in link if i.endswith('.o'))
    for arg in link:
        if arg.endswith('.o') and arg!=obj:shutil.copy2(orig/arg,src/arg)
    baseline=JIT/'stock'/name
    baseline.mkdir(parents=True,exist_ok=True)
    shutil.copy2(orig/(module+'.so'),baseline/(module+'.so'))
    print('start',name,[i for i in cmd if i.startswith(('-gencode','--use_fast_math','-O'))],flush=True)
    start=time.monotonic()
    for op in [cmd,link]:subprocess.run(op,cwd=src,check=True)
    print('built',name,flush=True)
    outputs={}
    for label,k in [('stock',baseline),('fixed',src)]:
        p=k/(module+'.so')
        outputs[label]=dict(path=str(p.relative_to(JIT)),sha256=sha(p),stock_sha=sha(orig/p.name),
          source_sha=sha(cu if label=='stock'else src/cu.name),ninja_sha=sha(orig/'build.ninja'),
          seconds=time.monotonic()-start,flags=[v for v in cmd if v.startswith(('-O','--use_fast_math','-gencode'))])
    return name,outputs
if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    with concurrent.futures.ThreadPoolExecutor(2)as th:
        results=dict(th.map(compile_kernel,EXPECTED))
    for variant in ('stock','fixed'):
        meta=dict(variant=variant,modules={k:v[variant]for k,v in results.items()})
        (JIT/(variant+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
