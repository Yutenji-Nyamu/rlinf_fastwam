"""Reuse a CPU task process after imports. Each verification creates its own simulator."""
from vision181_trials import *
def reuse():
    import gc
    from cabinet_preview75 import api
    import cabinet_preview75 as preview
    cached=api()
    preview.api=lambda:cached
    data=[d for d in read(HERE/'scan.json') if triggered(d)]
    mode=sys.argv[2] if len(sys.argv)>2 else 'guided'
    assert mode in ('guided','direct_open')
    for idx in json.loads(sys.argv[1]):
        d=data[idx]
        if (folder/(key(d)+'-'+mode+'.json')).exists()or (folder/(key(d)+'-'+mode+'.log')).exists():continue
        begin=time.monotonic()
        trial(d,mode)
        gc.collect()
        print('FINISHED',idx,round(time.monotonic()-begin,2),flush=True)
if __name__=='__main__':
    try:reuse();os._exit(0)
    except Exception:traceback.print_exc();os._exit(1)
