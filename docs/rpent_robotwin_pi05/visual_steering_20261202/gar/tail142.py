"""Finish the separate 19-case capture in the released two-card evaluation slot."""
import os
import subprocess
import time
import traceback


def finish(out):
    from gar_priority117 import B, STATE, read, save
    if out!=STATE/'cabinet-priority/gar117/one-selection':
        return
    q=read(STATE/'queue.json')
    if q.get('stage')!='gar142_evaluation' or q.get('pid')!=os.getppid() or q.get('cards')!=[5,6]:
        return
    root=out.parent/'recovery142'
    report=dict(start=time.time(),completed=False)
    try:
        from cabinet_collect113 import cpu_env,setting
        from timing137_gate import probe
        from gar_guard130e import bounded
        def eligible():
            r=read(STATE/'queue.json')
            return r.get('pid')==q['pid'] and r.get('stage')==q['stage'] and r.get('cards')==[5,6]
        def collect(seconds):
            return bounded(['/usr/bin/python3','-Bu',str(root/'route142_capture.py'),
                            '--cards','5,6','--lanes-per-card','2','--max-seconds','360'],540)
        report['before']=len(list((root/'cameras').glob('*.npz')))
        if report['before']!=19:
            report['capture']=probe(eligible,collect)
        report['after']=len(list((root/'cameras').glob('*.npz')))
        if report['after']!=19 or not eligible():
            return
        env=cpu_env()
        env.update(JAX_PLATFORMS='cpu',RLINF_CODE_WORKING_DIR=str(B/'rlinf'))
        for name in ('route142_pack.py','route142_check.py'):
            subprocess.run([setting('--pi05-python'),'-Bu',str(root/name)],check=True,
                           env=env,cwd=B/'rpent',timeout=450)
        report['completed']=True
    except Exception as exc:
        report['error']=type(exc).__name__
        traceback.print_exc()
    finally:
        report['end']=time.time()
        save(out/'capture-tail.json',report)
        print('held-out capture',report,flush=True)
