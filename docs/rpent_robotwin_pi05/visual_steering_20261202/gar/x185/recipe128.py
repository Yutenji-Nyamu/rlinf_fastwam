"""Build a separate B128 deck from the released B64 templates. Keep every old receipt."""
from pathlib import Path
import json,hashlib,os,sys
X=Path(__file__).resolve().parent
M=X.parent
H=M.parent/'handoff182'
A=M/'five182'
T=M/'x185b128'
Y=H/'x185b128'
P=H/'x185'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def replace(s,a,b):
    if a not in s:raise ValueError('template changed: '+a)
    return s.replace(a,b)

def build(file,s):
    def edit(old,new):
        nonlocal s
        s=replace(s,old,new)
    if file=='xdata.py':
        edit("D = H / 'x185'","D = H / 'x185b128'")
        edit('120000, 64','60000, 128')
        edit('reshape(STEPS,2,BATCH//2)','reshape(STEPS*2,2,32)')
        edit('    def batch(self, step, rank):','''    def batch(self, step, rank):
        # Match speed185.Feed: preserve the same order and semantic masks on each rank.
        pair=(self.piece(2*step,rank),self.piece(2*step+1,rank))
        return tuple(np.concatenate(x) for x in zip(*pair))

    def piece(self, step, rank):''')
        # All immutable inputs are read in place. Never write through the original paths.
        edit('    if (D/\'prepared.json\').is_file():',"""    if D.name=='x185b128':
        raise RuntimeError("Only recipe128.py prepares B128. Inputs are read-only aliases.")
    if (D/'prepared.json').is_file():""")
    elif file=='train185.py':
        edit('handoff182/x185/run','handoff182/x185b128/run')
        edit('real 64 batch','real 128 batch')
        edit('MICROS = (32, 16, 8)','MICROS = (64, 32, 16)')
        edit('step<=120000','step<=60000')
        edit('at 8x4, global batch held at 64','at 16x4, global batch held at 128')
        edit("['batch']==64","['batch']==128")
        edit('batch=64,version','batch=128,version')
        edit('32//micro','64//micro')
        edit("'global',64","'global',128")
        edit("test['accumulation']==32","test['accumulation']==64")
        edit('n==32 and','n==64 and')
        edit('32 windows','64 windows')
        edit('if i<2000:', 'if i<1000:')
        edit('((i+1-2000)/2000 if i<4000 else .1+.45*(1+math.cos(math.pi*(i+1-4000)/116000)))',
             '((i+1-1000)/1000 if i<2000 else .1+.45*(1+math.cos(math.pi*(i+1-2000)/58000)))')
        edit('[0,1999,2999,3999]', '[0,999,1499,1999]')
        edit('108000','54000')
        # Avoid changing the already-verified Florence kernel path on cache rebuild.
        edit('prompts, batch=micro)', 'prompts, batch=min(32,micro))')
        edit("            worker(args.mode, args.rank, args.fd, int(os.environ['X185_MICRO']))", """            from loader185 import run
            run(sys.modules[__name__],args.mode,args.rank,args.fd,int(os.environ['X185_MICRO']))""")
    elif file=='check185.py':
        edit('64-window','128-window')
        edit("rank*32,(rank+1)*32","rank*64,(rank+1)*64")
        edit('B64 DDP','B128 DDP')
        edit('32//micro','64//micro')
        edit("('probe',32),('probe',16),('probe',8)","('probe',64),('probe',32),('probe',16)")
        edit('rates(1999)[0] == 0 and rates(2000)[0]>0 and np.allclose(rates(3999),rates(4000)', 'rates(999)[0] == 0 and rates(1000)[0]>0 and np.allclose(rates(1999),rates(2000)')
        edit('119999','59999')
        edit('108000','54000')
        edit('120000','60000')
    elif file=='eval185.py':
        edit("OUT=H/'x185'","OUT=H/'x185b128'")
        edit('step-120000.pt','step-060000.pt')
    elif file=='infer185.py':
        edit("handoff182/x185'","handoff182/x185b128'")
    elif file=='loader185.py':
        edit('B64','B128')
        edit('len(ids)==32','len(ids)==64')
        edit('micro!=32','micro!=64')
        edit('BATCH==64','BATCH==128')
        edit("mode!='train'","mode not in ('train','probe')")
        edit('_next185(i,data,slots,table,STEPS)','_next185(i,data,slots,table,PROBE if probe else STEPS)')
        edit('        context=gpu_context.split(100,1)"""','''        context=gpu_context.split(100,1)
        if probe:
            ids,*rows=data.batch(i,rank)
            expected=table.index_select(0,torch.from_numpy(slots[ids]))
            assert torch.equal(expected,gpu_context.cpu())
            assert all(torch.equal(v.cpu(),torch.from_numpy(row)) for v,row in zip((p,a,m,v),rows))"""''')
    elif file=='retained.py':
        edit('t.progress()>0','t.progress()>=0')
        edit("manifest['batch']==64","manifest['batch']==128")
        # The source lease contains the full sequence, including the probe keys.
        edit('assert not probe and (local==keys).all()','assert (local==keys).all()')
        pos=s.index('        # Reuse the launcher')
        s=s[:pos]+"        return t.entry()\n"+s[s.index('    import inspect\n'):]
        edit("t.supervise('train')","t.supervise(os.environ['X185_PHASE'])")
    elif file=='switch185.py':
        edit("X=M/'x185'","X=M/'x185b128'")
        edit("Y=H/'x185'","Y=H/'x185b128'")
        edit('step-120000','step-060000')
        edit("['batch']==64","['batch']==128")
        edit("get('step')==120000","get('step')==60000")
        edit("            with exclusive():rc,msg=invoke(mode,X/'train185.py',[mode])","""            with exclusive():
                hot=os.environ.get('X185_PREFIX')
                script=X/('retained.py' if hot else 'train185.py')
                rc,msg=invoke(mode,script,[] if hot else [mode],dict(X185_PHASE=mode,X185_LOADER='prefetch'))""")
        edit("if not done(mode):return","""if not done(mode):return
        if mode=='train' and 'X185_PREFIX' in os.environ:
            os.close(int(Path(os.environ.pop('X185_PREFIX')).name))""")
        edit("str(A/'switch185.py')","str(A/'switch128.py')")
    compile(s,file,'exec')
    return s

def setup():
    manifest=json.loads((X/'released185.json').read_text())
    assert all(digest(X/name)==d for name,d in manifest.items())
    cfg=json.loads((P/'prepared.json').read_text())
    assert cfg['steps']==120000 and cfg['batch']==64 and cfg['draws']==digest(P/'draws.npy')
    assert not (Y/'probe.json').exists() and not (Y/'run/latest.json').exists()
    T.mkdir(exist_ok=True)
    Y.mkdir(exist_ok=True)
    result={}
    for name in list(manifest)+['loader185.py','retained.py','switch185.py']:
        dest=(A/'switch128.py' if name=='switch185.py' else T/name)
        raw=((A if name=='switch185.py' else X)/name).read_text()
        text=build(name,raw)
        dest.write_text(text)
        if name!='switch185.py':result[name]=digest(dest)
    for name in ['draws.npy','base','kinematics.npz','actions.npy','proprio.npy','lookup.npy','prompts.json','sources.json']:
        if not (Y/name).exists():(Y/name).symlink_to(P/name)
        assert (Y/name).samefile(P/name)
    (Y/'prepared.json').write_text(json.dumps(dict(cfg,batch=128,steps=60000),indent=2))
    (T/'released185.json').write_text(json.dumps(result,indent=2))
    print('B128 isolated training and evaluation with original inputs:',len(result),cfg['draws'])

if __name__=='__main__':setup()
