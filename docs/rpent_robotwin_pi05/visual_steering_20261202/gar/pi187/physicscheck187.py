from replayall187 import *
if len(sys.argv)==1:
    from cpu import AP,cfg
    tic=time.time()
    subprocess.run([AP,'-Bu',str(Path(__file__).resolve()),'check'],cwd=B/'rpent',
        env=dict(cfg,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),check=True)
    print('total_s',round(time.time()-tic,2))
else:
    import replayall187 as rp
    from unittest.mock import patch
    import numpy as np
    t0=time.time()
    rp.physics_imports()
    source=H/'poolplus186/full/x186/eval/step-050000/scores/autonomous'
    cases=[p for p in (source/'0'/'5').glob('*/result.json') if (out/('0-'+p.parent.name+'.json')).exists()and read(p)['success']]
    f=min(cases,key=lambda p:read(p)['steps'])
    before=read(out/('0-'+f.parent.name+'.json'))
    def compare(path,new):
        check=['t','seed','success','stable','steps','native_steps']
        assert all(before[a]==new[a] for a in check)
        report={key:new[key]for key in check}
        print('matched',report,file=sys.stderr)
        save(D/'all187/compare_discovery.json',dict(matched=report,elapsed=round(time.time()-t0,2)))
    with open(os.devnull,'w') as o,contextlib.redirect_stdout(o),patch.object(rp,'save',compare):
        rp.one(f.parent)
    sys.stderr.flush();os._exit(0)
