"""One online inference acceptance, then return to the unchanged Dojo owner."""
import json,time,sys,traceback
from pathlib import Path

def run_job(root,full,plan):
    if sorted(item[0] for item in full)!=[5,6]:raise ValueError('Expected physical 5/6')
    sys.path.insert(0,str(Path.home()/'deployment-20261130/dojo-kit-reuse56'))
    from reuse_job import run_bound,save,read
    base=root.parent
    save(root/'started.json',dict(time=time.time(),step=read(root/'ready.json')['step']))
    try:
        specification=read(root/'commands.json')
        results=[]
        for item in specification:
            try:
                duration=run_bound(item['argv'],read(Path(item['environment'])),item['cwd'],root/item['log'],item['timeout'])
                results.append(dict(name=item['name'],ok=True,seconds=duration))
            except Exception:
                # run_bound finishes its owned process-group cleanup first.
                # The other independent check can still produce useful evidence.
                results.append(dict(name=item['name'],ok=False,error=traceback.format_exc()))
            save(root/'result.json',dict(ok=all(x['ok'] for x in results),results=results,time=time.time()))
    except Exception:
        (root/'experiment-error.txt').write_text(traceback.format_exc())
    finally:
        save(root/'released.json',dict(time=time.time()))
