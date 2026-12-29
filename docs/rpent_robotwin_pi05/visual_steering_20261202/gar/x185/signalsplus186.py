"""Resume the established CPU-only gradient diagnostic on the full new pool.
Run from xplus186. No writes to model, optimizer, launch settings or draw table.
"""
import os,sys,time,json
from pathlib import Path
p=Path(__file__).resolve().parent
prev=p.parents[1]/'handoff182/x186'
root=prev.parent/'poolplus186/full/x186'
if __name__=='__main__':
    if len(sys.argv)==1:
        import train185
        cfg=train185.runtime()
        cfg.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',
            X186_POOLSET='full',X186_SEM_RATE='0.5',X186_EXTERNAL_PIN='1',
            OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',
            GAR185_HOME=str(root.parent),GAR185_LABELS=str(Path.home()/'gar183/poolplus186/full'))
        owner=json.loads((prev/'current.json').read_text())['worker']
        os.execve(train185.PY,[str(train185.PY),'-Bu',str(Path(__file__).resolve()),str(owner)],cfg)
    pid=int(sys.argv[1])
    def active():
        cmdline=Path('/proc')/str(pid)/'cmdline'
        return cmdline.is_file() and b'plusrun186.py' in cmdline.read_bytes()
    print('CPU diagnostic for',pid,flush=True)
    while active() and not (root/'ready_poolplus.json').is_file():
        time.sleep(10)
    if not active():raise SystemExit('job gone')
    audit=json.loads((root/'ready_poolplus.json').read_text())
    assert audit['passed'] and audit['added']==124 and audit['starts']==640086
    import recheck186 as rc
    rc.BASE=root
    rc.REPORT=root/'recheck186'
    rc.owner=pid
    assert rc.trainer.RUN==root/'run'
    rc.run()
