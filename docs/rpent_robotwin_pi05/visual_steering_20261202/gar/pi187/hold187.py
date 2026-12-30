"""Hold-out command replays. No reference plans, substeps or success read by path generation."""
from jointpath187 import *
run=D/'holdpath187'
if __name__=='__main__':
    run.mkdir(exist_ok=True)
    root=H/'astra187/v2'
    fixed=read(RESULT/'times.json')
    excluded=set(fixed['train'])|set(fixed['held_out'])
    seeds={f.parent.name:f.parent for folder in ('live','matched187','ahead187') for f in (root/folder).glob('*-x/result.json')
           if f.parent.name not in excluded and read(f).get('protocol')=='onepass187'}
    if (run/'chosen.json').exists():seeds={k:seeds[k] for k in read(run/'chosen.json')}
    else:save(run/'chosen.json',list(seeds))
    assert set(seeds).isdisjoint(excluded)
    print('run',len(seeds),flush=True)
    from cpu import AP,cfg
    import concurrent.futures as cf
    def job(x):
        key,mode=x
        src=seeds[key];out=dest/(key+'-'+mode+'.json')
        if not out.exists():
            rc=subprocess.call([AP,'-Bu',str(Path(__file__).with_name('jointpath187.py')),str(src),mode],
                env=dict(cfg,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',stdin=subprocess.DEVNULL)
            assert rc==0 and out.is_file()
        val=read(out);ref=read(src/'result.json')
        return dict(key=key,mode=mode,orig=ref['success'],orig_stable=ref['stable'],**val)
    with cf.ThreadPoolExecutor(max_workers=5)as pp:
        result=list(pp.map(job,[(k,mode)for mode in ['constant','pred']for k in seeds]))
    save(run/'comparison.json',result)
    print('complete',len(result))
