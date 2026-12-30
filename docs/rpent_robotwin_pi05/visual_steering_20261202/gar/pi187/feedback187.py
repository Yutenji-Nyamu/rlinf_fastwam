"""Check every proposed wrist constraint. Advice only, never apply a subset silently."""
from pathlib import Path
import sys,time,json,os,collections,hashlib
import numpy as np
root=Path(__file__).resolve().parents[2]/'handoff182/astra187'
sys.path.insert(0,str(root))
from free187 import convert
live=root/'v2/live'
spool=root/'v2/spool'
def check(draft,edits):
    slots=collections.defaultdict(list)
    for e in edits:
        if e['target']!='opening':slots[(e['slot'],e['arm'])].append(e)
    failed=[]
    for (s,side),row in slots.items():
        try:convert('pi',draft,row)
        except ValueError as exc:failed.append([s,side,str(exc)[:100]])
    return failed
def emit(d,f):
    j=int(f.stem.split('-')[-1])
    if j==0:return
    buf=f.read_bytes()
    if not json.loads(buf).get('issue'):return
    h=hashlib.sha256(buf).hexdigest()
    path=spool/(d.name+'.'+h+'.ik')
    if path.exists():return
    hist=json.loads((d/'trace.json').read_bytes())
    if len(hist)<j:return
    out=check(np.load(d/f'frame-{j-1:03d}.npy'),hist[j-1]['answer']['edits'])
    tmp=path.with_suffix('.iktmp')
    tmp.write_text(json.dumps({'sha':h,'bad':out}));tmp.replace(path)
if __name__=='__main__':
    seen=set()
    while not(spool/'done').exists() and not (Path(__file__).parent/'feedback.stop').exists():
        try:
            for name in json.loads((live.parent/'progress.json').read_bytes())['active']:
                if not name.endswith('-pi'):continue
                d=live/name
                f=max(d.glob('frame-*.json'),default=None)
                if f and f not in seen and f.with_suffix('.npy').exists():
                    emit(d,f)
                    seen.add(f)
        except Exception as ex:print(type(ex).__name__,str(ex)[:90],flush=True)
        time.sleep(1)
