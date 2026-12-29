"""Materialize an independent fork of the accepted X186 training entry."""
from pathlib import Path
import os,hashlib,json

D=Path(__file__).resolve().parent
M=D.parent
S=M/'x186'
assert D.name=='xplus186'
hist={}


def read(name,root=S):
    p=root/name
    hist[str(p.relative_to(M))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p.read_text()


def store(name,source):
    compile(source,name,'exec')
    target=D/name
    tmp=target.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text(source)
    tmp.replace(target)
    hist[str(target.relative_to(M))]=hashlib.sha256(target.read_bytes()).hexdigest()


def one(text,before,after):
    assert text.count(before)==1,before
    return text.replace(before,after)


def replace(text,begin,end,after):
    a=text.index(begin)
    b=text.index(end,a+len(begin))
    return text[:a]+after+text[b:]


def generate():
    for name in ('guideplan186.py','xmodel.py','loader185.py'):
        store(name,read(name))
    s=read('xdata.py')
    s=one(s,"H = G / 'handoff182'","from poolplus186 import dirs\nH = dirs(os.getenv('X186_POOLSET','full'))[0]")
    s=replace(s,'def source_dir():','def guide_mask(','''def prepare():
    from poolplus186 import merge
    merge(os.getenv('X186_POOLSET','full'))


''')
    store('xdata.py',s)
    s=read('semguide186.py')
    s=one(s,'    n = len(w.action)','    meta = read(D/"prepared.json")\n    episodes = meta["episodes"]\n    n = len(w.action)')
    s=one(s,'(617684,20)','(meta["starts"],20)')
    s=s.replace('2799','episodes').replace('2800','(episodes+1)')
    store('semguide186.py',s)
    s=read('labels185.py',M/'pi185')
    s=one(s,'        self.bridge = build(home)','''        self.bridge = build(home)
        spans = json.loads((home/'pi185/label_sources.json').read_bytes())''')
    s=one(s,'                meta = z.metadata() or {}','''                meta = z.metadata() or {}
                origins = [v['meta'] for v in spans if v['start']<=a<b<=v['stop']]
                if origins != [meta]:
                    raise ValueError(f'mismatched teacher or physical range in {path}')
                meta.pop('source')  # verified per range above, all other fields must match''')
    s=replace(s,'if __package__:', 'class Reader:', '''from pi185.physical185 import build
from pi185.fk185 import collaboration


''')
    store('poolplus_reader.py',s[:s.index('def open_reader(')])
    s=read('joint186.py')
    s=one(s,'from pi185.labels185 import Reader','from poolplus_reader import Reader')
    s=one(s,"receipt['keys'] != 617684","receipt['keys'] != json.loads((home/'x186/prepared.json').read_bytes())['starts']")
    s=replace(s,"    home = Path(os.environ.get('GAR185_HOME'",'    if root.resolve()',"""    from poolplus186 import dirs
    home,root = dirs(os.getenv('X186_POOLSET','full'))
""")
    s=one(s,"    if not external:\n        for path in files:", """    if external:
        # The original ordered185 holder does not own the new suffix.
        for path in files:
            if int(path.stem.split('-')[1])>=617684:
                held.append(pin(path))
    if not external:
        for path in files:""")
    s=one(s,"            for path in files:\n                with path.open('rb')", """            for path in files:
                if int(path.stem.split('-')[1])>=617684: continue
                with path.open('rb')""")
    assert '.75*min(1.,k/500)' in s and '.30*min(1.,k/250)' in s
    store('joint186.py',s)
    s=read('prefix186.py')
    s=one(s,"SRC = H/'x185b128'","from poolplus186 import SRC")
    s=replace(s,"    path = Path(os.environ['X185_PREFIX'])","    assert os.readlink(path)", """    keeper=read(SRC/'hold186.json')
    snapshot=read(SRC/'hold186-source.json')
    assert all(digest(SRC/f)==s for f,s in snapshot['files'].items())
    path=Path(keeper['path'])
    assert path.parent == Path('/proc',str(int(keeper['pid'])),'fd')
""")
    s=one(s,"int(os.environ['X185_INODE'])","keeper['ino']")
    s=one(s,"archive['batch'] == 128 and archive['active'] == 718172","archive['batch'] == 256 and archive['active'] == 728972 and archive['draws']==snapshot['draws']")
    s=replace(s,"        n,wrong = len(src[half]),0","        write(receipt,record)", """        # Exact reference test with the original prefill batch membership.
        # Re-encoding arbitrary reordered 32-row blocks can change BF16 values.
        count = 64
        cut = (len(old_keys)+1)//2
        test = np.r_[32:32+count,cut+32:cut+32+count]
        expected = _build_new(proc,base,old_keys[test],rank,micro,cached)
        sl = slice(rank*count,(rank+1)*count)
        wrong = int((expected[sl].view(torch.int16)!=old[test[sl]].view(torch.int16)).flatten(1).any(1).sum())
        record = dict(token=token,checked=count,mismatched=wrong,passed=_both(wrong==0))
""")
    store('prefix186.py',s)
    s=read('train185.py')
    s=one(s,'handoff182/x186/run',"handoff182/poolplus186'/os.getenv('X186_POOLSET','full')/'x186/run")
    s=one(s,"    if not args.inner:", """    if os.getenv('X186_POOLSET','full') not in ('seed','full'):
        raise ValueError('unknown poolplus186 deck')
    if args.mode=='train' and os.getenv('X186_POOLSET','full')!='full':
        raise ValueError('training requires full deck')
    if not args.inner:""")
    s=one(s,'import check186data as check185','import poolplus_check as check185')
    s=one(s,"    assert meta['base']==UPSTREAM","    assert meta['base']==UPSTREAM and meta['variant']=='poolplus186'")
    s=one(s,'            return (*base,*labels_cpu(self.source,base[0]))',"""            ids=base[0]
            labels=labels_cpu(self.source,ids)
            use=ids>=824493
            if use.any() and not hasattr(self,'verified'):
                physical=self.source.bridge.current[ids[use]]
                assert np.array_equal(physical,self.starts[ids[use]]) and (physical>=617684).all()
                assert labels[3][use,0].all() and np.isfinite(labels[2][use,0]).all()
                self.verified=True
                print('poolplus186 verified recovery',dict(step=i+1,rank=rank,draw_ids=ids[use].tolist(),
                      physical=physical.tolist(),frames=labels[0][use].tolist()),flush=True)
            return (*base,*labels)""")
    s=one(s,'    data.source=reader(rank)','''    data.source=reader(rank)
    plus_count=(data.draws>=824493).sum(1).cumsum()
    assert int(plus_count[-1])==read(D/'prepared.json')['added_draws']''')
    s=one(s,'data_row=dict(step=i+1,parts=metrics','data_row=dict(step=i+1,pool="poolplus186",added_through=int(plus_count[i]),parts=metrics')
    s=one(s,'window=160,version=VERS','window=160,version=VERS,pool="poolplus186",draws=read(RUN.parent/"prepared.json")["draws"]')
    s=one(s,'        restore(raw,ck)',"""        assert ck['pool']=='poolplus186' and ck['draws']==read(D/'prepared.json')['draws']
        restore(raw,ck)""")
    s=one(s,'version=VERS,evaluation=compare','version=VERS,pool="poolplus186",draws=read(RUN.parent/"prepared.json")["draws"],evaluation=compare')
    store('train185.py',s)
    guard="    if args.mode=='train' and os.getenv('X186_POOLSET','full')!='full':"
    probe=one(s,guard,"    if args.mode!='probe':raise ValueError('diagnostic only')\n"+guard)
    probe=one(probe,"            from loader185 import run","            from buckets186 import run")
    store('benchtrain186.py',probe)
    (D/'source_recipe.json').write_text(json.dumps(hist,sort_keys=True,indent=1))
    print('generated',len(hist),'source and output hashes')


if __name__=='__main__':
    generate()
