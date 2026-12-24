"""Audit GAR's optimizer over a complete run, including both cache boundaries, on CPU."""
from pathlib import Path
import os,sys,subprocess,math,ast,textwrap,json,hashlib,inspect,tempfile
from types import SimpleNamespace
M=Path(__file__).resolve().parent
G=M.parent
def verify(src,manager,root,builder):
    import torch
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    read=lambda p:json.loads(p.read_bytes())
    rec=read(root/'recipe.json')
    opt=rec['optimizer']
    assert opt['lr_scheduler']=='lerobot_cosine_decay_with_warmup'
    assert opt['lr_warmup_steps']==1000 and rec['steps']==100000
    tree=ast.parse(src.read_text())
    fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name=='get_lr_scheduler')
    ns={'math':math,'Optimizer':torch.optim.Optimizer,'torch':torch}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(src),'exec'),ns)
    factory=ns['get_lr_scheduler']
    assert 'num_training_steps=total_steps' in manager.read_text()
    # Read the actual template literal that generates train142.py.
    block=next(x.value for x in ast.walk(ast.parse(builder.read_text()))if isinstance(x,ast.Constant) and isinstance(x.value,str) and 'schedule=edges(' in x.value and 'recipe_file=' in x.value)
    template=block[block.index('    recipe_file='):block.index('    loc=')]
    chosen=compile(textwrap.dedent(template),'generated-trainer','exec')
    def horizon(path,edges):
        a=SimpleNamespace(optim=SimpleNamespace(**opt))
        exec(chosen,dict(READ=read,root=path.parent,name=path.name,a=a,schedule=edges))
        return a.optim.total_training_steps
    bounds=[0,33500,66500,100000]
    with tempfile.TemporaryDirectory()as td:
        dest=Path(td)
        new=horizon(dest,bounds)
        assert new==100000 and horizon(dest,[0,25000,50000,75000,100000])==100000
        r={**rec,'optimizer':{**opt,'total_training_steps':new}}
        (dest/'recipe.json').write_text(json.dumps(r))
        assert horizon(dest,bounds)==new
    old=horizon(root,bounds)
    assert old==30000
    def create(h):
        p=torch.nn.Parameter(torch.tensor(1.,dtype=torch.float64))
        o=torch.optim.SGD([p],lr=opt['lr'])
        lr=factory(opt['lr_scheduler'],o,opt['lr_warmup_steps'],h,min_lr=opt['min_lr'])
        return o,lr
    def run(h,split):
        o,s=create(h);values=[]
        for step in range(100001):
            if split and step in [33500,66500]:
                osd,ssd=o.state_dict(),s.state_dict()
                o,s=create(h)
                o.load_state_dict(osd);s.load_state_dict(ssd)
            assert s.last_epoch==step
            values.append(o.param_groups[0]['lr'])
            if step==100000:break
            o.step();s.step()
        assert values[-1]==opt['min_lr']
        return values
    out={'boundaries':bounds,'scheduler':opt['lr_scheduler'],'warmup_steps':opt['lr_warmup_steps'],'schedule_source':hashlib.sha256(ast.get_source_segment(src.read_text(),fn).encode()).hexdigest(),'rows':{}}
    for h in [old,new]:
        values=run(h,False)
        split=run(h,True)
        assert values==split
        out['rows'][str(h)]=dict(values={t:values[t]for t in [0,999,1000,30000,33500,50000,66500,90000,100000]},
            mean=[sum(values[l:r])/(r-l) for l,r in zip(bounds,bounds[1:])],resumed_equal=len(values),maximum=max(values))
    print(json.dumps(out,indent=2))
    (G/'carry169'/'schedule169.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='cpu':verify(*map(Path,sys.argv[2:]))
    else:
        from run152 import B,JOBS,PY
        folder=B/'rlinf/rlinf/hybrid_engines/fsdp'
        builder=M/'candidate169.py' if (M/'candidate169.py').exists() else M/'build159.py'
        subprocess.run([PY,'-B',__file__,'cpu',folder/'utils.py',folder/'fsdp_model_manager.py',JOBS/'gar159-one',builder],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),check=True)
